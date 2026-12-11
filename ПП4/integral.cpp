#include "lab4.h"

#include <mpi.h>

#include <iomanip>
#include <iostream>

namespace
{
    constexpr int defaultRectangles = 1'000'000;

    void integrate(int rectangles, int rank, int processCount)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        const double startTime = MPI_Wtime();

        const Range local = splitRange(rectangles, processCount, rank);
        const double step = 1.0 / rectangles;
        double localSum = 0.0;
        for (int i = local.first; i < local.first + local.count; ++i)
        {
            const double midpoint = (i + 0.5) * step;
            localSum += midpoint * midpoint;
        }
        
        const double partialIntegral = localSum * step;
        double integral = 0.0;
        MPI_Allreduce(&partialIntegral, &integral, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        const double localTime = MPI_Wtime() - startTime;
        double elapsedTime = 0.0;
        MPI_Reduce(&localTime, &elapsedTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0)
        {
            std::cout << std::setprecision(15) << "Интеграл: " << integral << '\n';
            printTime(elapsedTime);
        }
    }
}

int runIntegral(int argc, char* argv[], int rank, int processCount)
{
    const int rectangles = argc == 3 ? positiveInteger(argv[2]) : defaultRectangles;
    if (argc > 3 || rectangles == 0)
        return invalidArguments(rank);

    integrate(rectangles, rank, processCount);
    return 0;
}
