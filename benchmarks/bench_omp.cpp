/*
 * bench_omp.cpp -- what synchronization costs on this machine, for the scaling discussion.
 *
 *   OMP_PLACES=cores OMP_PROC_BIND=close ./build/bench_omp [--csv results/omp_costs.csv]
 *
 * For p = 1, 2, 4, ..., 20 threads (one per physical core):
 *   fork_join   an empty `#pragma omp parallel for` with p iterations: the cost every layer pays
 *               once (our kernels open one parallel region per layer and end on its barrier)
 *   barrier     one `#pragma omp barrier` inside a running region
 *   reduce      summing p partial arrays of n floats into one (what a layer would need if it
 *               were split over INPUT channels: every thread holds a partial sum of the whole
 *               output). Three algorithms from the collective-communication lecture:
 *                 linear   thread 0 adds all p arrays                     (p-1) steps of n
 *                 mst      binomial tree, log2(p) rounds, pairs add        log2(p) steps of n
 *                 bucket   reduce-scatter: thread t sums slice t of all p  (p-1) steps of n/p each
 *               for n = 1K ... 1M floats (4 KB ... 4 MB; a 40x40x128 layer output is 0.8 MB).
 * We split every layer over OUTPUT channels and rows instead, so our kernels never reduce:
 * their only cost from this list is fork_join (+ the barrier at its end).
 * Times are TSC ticks x 3.4/2.4 cycles (ece028 convention) and microseconds; best of 9.
 */
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common.h"

using namespace fastyolo;

static double us_per_tick = 0;

template <class F> static double best_ticks(F f, int reps) {
    double best = 1e300;
    for (int t = 0; t < 9; t++) {
        const uint64_t a = rdtsc();
        for (int r = 0; r < reps; r++) f();
        best = std::min(best, (double)(rdtsc() - a) / reps);
    }
    return best;
}

int main(int argc, char **argv) {
    const char *csv = (argc > 2 && !strcmp(argv[1], "--csv")) ? argv[2] : nullptr;
    { /* TSC rate */
        const double w0 = omp_get_wtime(); const uint64_t t0 = rdtsc();
        while (omp_get_wtime() - w0 < 0.1) {}
        us_per_tick = (omp_get_wtime() - w0) * 1e6 / (double)(rdtsc() - t0);
    }
    const double tsc_ghz = 1e-3 / us_per_tick;
    if (tsc_ghz < 2.35 || tsc_ghz > 2.45) fprintf(stderr, "warning: TSC %.2f GHz, not ece028's 2.40\n", tsc_ghz);
    const int maxp = std::min(20, omp_get_max_threads() > 0 ? omp_get_num_procs() : 1);
    std::vector<int> ps;
    for (int p : {1, 2, 4, 6, 8, 10, 12, 16, 20}) if (p <= maxp) ps.push_back(p);
    const std::vector<int> ns = {1024, 16384, 131072, 1048576};
    const int nmax = ns.back();

    FILE *f = csv ? fopen(csv, "w") : nullptr;
    if (f) fprintf(f, "what,threads,n_floats,us,cycles\n");
    auto emit = [&](const char *what, int p, int n, double ticks) {
        const double us = ticks * us_per_tick, cyc = ticks * 3.4 / 2.4;
        printf("  %-14s p=%2d  n=%8d  %10.2f us  %12.0f cycles\n", what, p, n, us, cyc);
        if (f) fprintf(f, "%s,%d,%d,%.4f,%.0f\n", what, p, n, us, cyc);
    };

    /* p partial arrays + the result, allocated once and first-touched by their owner thread */
    std::vector<float *> part(20);
    for (int t = 0; t < 20; t++) part[t] = alloc_aligned(nmax);
    float *res = alloc_aligned(nmax);
#pragma omp parallel num_threads(maxp)
    {
        const int t = omp_get_thread_num();
        for (int i = 0; i < nmax; i++) part[t][i] = 1.0f;
    }

    printf("OpenMP synchronization and reduction costs, TSC %.2f GHz, cycles = TSC x 3.4/2.4\n", tsc_ghz);
    for (int p : ps) {
        omp_set_num_threads(p);
        emit("fork_join", p, 0, best_ticks([&] {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < p; i++) { volatile int x = i; (void)x; }
        }, 2000));
        double bt = 0;
        {
            const int B = 2000;
            double best = 1e300;
            for (int tr = 0; tr < 9; tr++) {
                uint64_t a = 0, b = 0;
#pragma omp parallel
                {
#pragma omp barrier
#pragma omp master
                    a = rdtsc();
                    for (int i = 0; i < B; i++) {
#pragma omp barrier
                    }
#pragma omp master
                    b = rdtsc();
                }
                best = std::min(best, (double)(b - a) / B);
            }
            bt = best;
        }
        emit("barrier", p, 0, bt);
        for (int n : ns) {
            /* linear: thread 0 sums everything (the other threads only reach the barrier) */
            emit("reduce_linear", p, n, best_ticks([&] {
#pragma omp parallel
                {
#pragma omp master
                    {
                        std::memcpy(res, part[0], n * sizeof(float));
                        for (int s = 1; s < p; s++)
                            for (int i = 0; i < n; i++) res[i] += part[s][i];
                    }
                }
            }, 20));
            /* mst: binomial tree; round d: thread t (t % 2d == 0) adds thread t+d's array */
            emit("reduce_mst", p, n, best_ticks([&] {
#pragma omp parallel
                {
                    const int t = omp_get_thread_num();
                    for (int d = 1; d < p; d *= 2) {
                        if (t % (2 * d) == 0 && t + d < p)
                            for (int i = 0; i < n; i++) part[t][i] += part[t + d][i];
#pragma omp barrier
                    }
                }
            }, 20));
            /* bucket: reduce-scatter, thread t owns slice t of the result and sums it over all p arrays */
            emit("reduce_bucket", p, n, best_ticks([&] {
#pragma omp parallel
                {
                    const int t = omp_get_thread_num();
                    const int lo = (int)((long)n * t / p), hi = (int)((long)n * (t + 1) / p);
                    std::memcpy(res + lo, part[0] + lo, (size_t)(hi - lo) * sizeof(float));
                    for (int q = 1; q < p; q++)
                        for (int i = lo; i < hi; i++) res[i] += part[q][i];
                }
            }, 20));
        }
    }
    if (f) { fclose(f); printf("wrote %s\n", csv); }
    return 0;
}
