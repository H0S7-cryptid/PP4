#include "lab4.h"

#define NOMINMAX
#include <Windows.h>
#include <mpi.h>

#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <new>

Range splitRange(int size, int parts, int index)
{
    const int base = size / parts;
    const int remainder = size % parts;
    return {index * base + std::min(index, remainder), base + (index < remainder ? 1 : 0)};
}

int positiveInteger(std::string_view text)
{
    int value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0 ? value : 0;
}

void printTime(double elapsedTime)
{
    std::cout << std::fixed << std::setprecision(9)
              << "Время вычисления (с): " << elapsedTime << '\n';
}

namespace
{
    void printUsage(std::ostream& output)
    {
        output << "Запуск через MPI\n"
               << "  mpiexec -n P ПП4.exe integral [число_прямоугольников]\n"
               << "  mpiexec -n P ПП4.exe matrix строки столбцы [--ones] [--no-output]\n";
    }

    int run(int argc, char* argv[], int rank, int processCount)
    {
        if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help"))
        {
            if (rank == 0)
                printUsage(std::cout);
            return 0;
        }

        const std::string_view command(argv[1]);
        if (command == "integral")
            return runIntegral(argc, argv, rank, processCount);
        if (command == "matrix")
            return runMatrix(argc, argv, rank, processCount);
        return invalidArguments(rank);
    }
}

int invalidArguments(int rank)
{
    if (rank == 0)
    {
        std::cerr << "Неверные параметры. Укажите положительные размеры в пределах диапазона int.\n"
                  << "Для матрицы произведение размеров также должно помещаться в int и в память процесса.\n";
        printUsage(std::cerr);
    }
    return 1;
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    int rank = 0;
    int processCount = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);
    if (rank == 0)
        SetConsoleOutputCP(CP_UTF8);

    try
    {
        const int status = run(argc, argv, rank, processCount);
        MPI_Finalize();
        return status;
    }
    catch (const std::bad_alloc&)
    {
        std::cerr << "Недостаточно памяти для расчёта на процессе " << rank << ".\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
