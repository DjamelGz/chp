#include <omp.h>
#include <cmath>

extern "C" {

void cosine_similarity(double* query,
                       double* docs,
                       double* results,
                       int n_docs,
                       int dim,
                       int n_threads)
{
    omp_set_num_threads(n_threads); // 🔥 IMPORTANT FIX

    #pragma omp parallel for
    for (int i = 0; i < n_docs; i++)
    {
        double dot = 0.0;
        double norm_q = 0.0;
        double norm_d = 0.0;

        for (int j = 0; j < dim; j++)
        {
            double q = query[j];
            double d = docs[i * dim + j];

            dot += q * d;
            norm_q += q * q;
            norm_d += d * d;
        }

        results[i] = dot / (sqrt(norm_q) * sqrt(norm_d) + 1e-10);
    }
}

}