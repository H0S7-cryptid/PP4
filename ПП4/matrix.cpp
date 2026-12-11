#include "lab4.h"

#include <mpi.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

// Команда matrix начинается в runMatrix() внизу файла.
// Номера в комментариях показывают порядок выполнения.

namespace
{
    constexpr int partialResultTag = 1;

    struct Grid
    {
        int rows;
        int columns;
    };

    Grid processGrid(int processCount)
    {
        // Ищем делитель до квадратного корня, чтобы стороны сетки были близки.
        int rowGroups = 1;
        for (int divisor = 2; divisor <= processCount / divisor; ++divisor)
        {
            if (processCount % divisor == 0)
                rowGroups = divisor;
        }
        return {rowGroups, processCount / rowGroups};
    }

    struct Block
    {
        Range rows;
        Range columns;
    };

    Block blockFor(int rank, Grid grid, int rows, int columns)
    {
        // Деление даёт номер группы строк, остаток даёт номер группы столбцов.
        return {splitRange(rows, grid.rows, rank / grid.columns),
                splitRange(columns, grid.columns, rank % grid.columns)};
    }

    struct Matrix
    {
        // Храним все строки подряд в одном массиве.
        Matrix(int rows, int columns)
            : columns(columns), elements(static_cast<std::size_t>(rows) * columns)
        {
        }

        double operator()(int row, int column) const
        {
            // Пропускаем предыдущие строки и сдвигаемся на номер столбца.
            return elements[static_cast<std::size_t>(row) * columns + column];
        }

        int columns;
        std::vector<double> elements;
    };

    class BlockDistribution
    {
    public:
        BlockDistribution(int processCount, int localElements)
            : sendCounts(processCount, 0), receiveCounts(processCount, 0),
              displacements(processCount, 0), sendTypes(processCount, MPI_DOUBLE),
              receiveTypes(processCount, MPI_DOUBLE)
        {
            // Каждый процесс получает свой блок от процесса 0.
            receiveCounts[0] = localElements;
        }

        BlockDistribution(const BlockDistribution&) = delete;
        BlockDistribution& operator=(const BlockDistribution&) = delete;

        ~BlockDistribution()
        {
            // 8. При выходе из multiply() освобождаем созданные описания блоков.
            for (std::size_t i = 0; i < sendTypes.size(); ++i)
            {
                if (sendCounts[i] != 0)
                    MPI_Type_free(&sendTypes[i]);
            }
        }

        void addSubarray(int destination, int dimensions, const int sizes[],
                         const int subsizes[], const int starts[])
        {
            // Указываем MPI, какие элементы взять из исходного массива.
            MPI_Type_create_subarray(dimensions, sizes, subsizes, starts, MPI_ORDER_C,
                                     MPI_DOUBLE, &sendTypes[destination]);
            MPI_Type_commit(&sendTypes[destination]);
            // Одно описание охватывает весь блок.
            sendCounts[destination] = 1;
        }

        void distribute(const std::vector<double>& source, std::vector<double>& local) const
        {
            // Для пустых массивов подставляем адрес переменной. Данных через него не передаём.
            double emptySource = 0.0;
            double emptyDestination = 0.0;
            // В рассылке участвуют все процессы. Данные отправляет процесс 0.
            MPI_Alltoallw(source.empty() ? &emptySource : source.data(),
                          sendCounts.data(), displacements.data(), sendTypes.data(),
                          local.empty() ? &emptyDestination : local.data(),
                          receiveCounts.data(), displacements.data(), receiveTypes.data(),
                          MPI_COMM_WORLD);
        }

    private:
        std::vector<int> sendCounts;
        std::vector<int> receiveCounts;
        std::vector<int> displacements;
        std::vector<MPI_Datatype> sendTypes;
        std::vector<MPI_Datatype> receiveTypes;
    };

    struct MatrixOptions
    {
        int rows = 0;
        int columns = 0;
        bool ones = false;
        bool printResult = true;
    };

    bool readMatrixOptions(int argc, char* argv[], MatrixOptions& options)
    {
        // После команды matrix должны идти число строк и число столбцов.
        if (argc < 4)
            return false;

        options.rows = positiveInteger(argv[2]);
        options.columns = positiveInteger(argv[3]);
        // Проверяем положительные размеры и предел числа элементов для MPI.
        if (options.rows == 0 || options.columns == 0 ||
            options.rows > std::numeric_limits<int>::max() / options.columns)
            return false;

        const auto elementCount = static_cast<std::size_t>(options.rows) * options.columns;
        if (elementCount > std::vector<double>().max_size())
            return false;

        // Читаем необязательные флаги. Повторный или неизвестный флаг считаем ошибкой.
        for (int i = 4; i < argc; ++i)
        {
            const std::string_view flag(argv[i]);
            if (flag == "--ones" && !options.ones)
                options.ones = true;
            else if (flag == "--no-output" && options.printResult)
                options.printResult = false;
            else
                return false;
        }
        return true;
    }

    void collectProduct(std::vector<double>& result, const std::vector<double>& partial,
                        std::vector<double>& incoming, Block local,
                        Grid grid, int rows, int rank, int processCount)
    {
        if (rank != 0)
        {
            // Рабочий процесс отправляет свои суммы. При нуле строк отправка пропускается.
            if (local.rows.count != 0)
                MPI_Send(partial.data(), local.rows.count, MPI_DOUBLE, 0, partialResultTag, MPI_COMM_WORLD);
            return;
        }

        // Процесс 0 начинает сборку со своих частичных сумм.
        std::copy(partial.begin(), partial.end(), result.begin());
        for (int source = 1; source < processCount; ++source)
        {
            // По номеру отправителя находим его строки и пропускаем пустые группы.
            const Range sourceRows = splitRange(rows, grid.rows, source / grid.columns);
            if (sourceRows.count == 0)
                continue;

            MPI_Recv(incoming.data(), sourceRows.count, MPI_DOUBLE, source, partialResultTag,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // Прибавляем полученную сумму к соответствующей строке результата.
            for (int row = 0; row < sourceRows.count; ++row)
                result[sourceRows.first + row] += incoming[row];
        }
    }

    bool multiply(const MatrixOptions& options, int rank, int processCount)
    {
        // 2. Каждый процесс определяет, какие строки и столбцы ему достались.
        const Grid grid = processGrid(processCount);
        const Block local = blockFor(rank, grid, options.rows, options.columns);
        const bool hasBlock = local.rows.count != 0 && local.columns.count != 0;
        
        // Полную матрицу и исходный вектор хранит только процесс 0.
        Matrix matrix(rank == 0 ? options.rows : 0, options.columns);
        std::vector<double> inputVector(rank == 0 ? options.columns : 0);
        Matrix localMatrix(local.rows.count, local.columns.count);

        std::vector<double> localVector(hasBlock ? local.columns.count : 0);
        // Храним по одной частичной сумме на каждую локальную строку.
        std::vector<double> partial(local.rows.count, 0.0);
        std::vector<double> result(rank == 0 ? options.rows : 0, 0.0);
        std::vector<double> incoming(rank == 0 ? local.rows.count : 0);

        BlockDistribution matrixDistribution(processCount, static_cast<int>(localMatrix.elements.size()));
        BlockDistribution vectorDistribution(processCount, static_cast<int>(localVector.size()));

        if (rank == 0)
        {
            // 3. Заполняем матрицу и вектор случайными числами или единицами.
            std::mt19937 generator(42);
            std::uniform_int_distribution<int> randomValue(-9, 9);
            const auto nextValue = [&]() { return options.ones ? 1 : randomValue(generator); };
            std::generate(matrix.elements.begin(), matrix.elements.end(), nextValue);
            std::generate(inputVector.begin(), inputVector.end(), nextValue);

            // Для каждого непустого блока описываем его область в матрице и отрезок вектора.
            const int sizes[] = {options.rows, options.columns};
            for (int destination = 0; destination < processCount; ++destination)
            {
                const Block block = blockFor(destination, grid, options.rows, options.columns);
                if (block.rows.count == 0 || block.columns.count == 0)
                    continue;

                const int subsizes[] = {block.rows.count, block.columns.count};
                const int starts[] = {block.rows.first, block.columns.first};
                matrixDistribution.addSubarray(destination, 2, sizes, subsizes, starts);
                vectorDistribution.addSubarray(destination, 1, &sizes[1], &subsizes[1], &starts[1]);
            }
        }

        // 4. Ждём готовности всех процессов, запускаем таймер и раздаём данные.
        MPI_Barrier(MPI_COMM_WORLD);
        const double startTime = MPI_Wtime();
        matrixDistribution.distribute(matrix.elements, localMatrix.elements);
        vectorDistribution.distribute(inputVector, localVector);

        // 5. Для каждой своей строки складываем произведения по своим столбцам.
        for (int row = 0; row < local.rows.count; ++row)
        {
            for (int column = 0; column < local.columns.count; ++column)
                partial[row] += localMatrix(row, column) * localVector[column];
        }

        // 6. Процесс 0 собирает частичные суммы. После сборки заканчиваем замер.
        collectProduct(result, partial, incoming, local, grid, options.rows, rank, processCount);
        const double elapsedTime = MPI_Wtime() - startTime;
        if (rank != 0)
            return true;

        // 7. Процесс 0 печатает время и, если включён вывод, итоговый вектор.
        if (options.printResult)
        {
            std::cout << std::setprecision(15) << "Результат:";
            for (const double value : result)
                std::cout << ' ' << value;
            std::cout << '\n';
        }
        printTime(elapsedTime);

        // При заполнении единицами сумма в каждой строке равна числу столбцов.
        if (!options.ones)
            return true;

        const bool correct = std::all_of(result.begin(), result.end(),
                                         [&](double value) { return value == options.columns; });
        if (correct)
            std::cout << "Проверка пройдена. Каждый элемент результата равен " << options.columns << ".\n";
        else
            std::cerr << "Проверка не пройдена. Каждый элемент результата должен быть равен "
                      << options.columns << ".\n";
        return correct;
    }
}

int runMatrix(int argc, char* argv[], int rank, int processCount)
{
    // 1. Каждый процесс читает параметры и при корректном вводе запускает умножение.
    MatrixOptions options;
    if (!readMatrixOptions(argc, argv, options))
        return invalidArguments(rank);

    // После возврата main() завершит MPI. Код 0 означает успех, код 1 означает ошибку.
    return multiply(options, rank, processCount) ? 0 : 1;
}
