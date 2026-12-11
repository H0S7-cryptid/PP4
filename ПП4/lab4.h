#pragma once

#include <string_view>

struct Range
{
    int first;
    int count;
};

Range splitRange(int size, int parts, int index);
int positiveInteger(std::string_view text);
void printTime(double elapsedTime);
int invalidArguments(int rank);

int runIntegral(int argc, char* argv[], int rank, int processCount);
int runMatrix(int argc, char* argv[], int rank, int processCount);
