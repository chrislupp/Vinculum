#include "vinculum.h"

#include <iostream>

int main() {
    std::cout << "Vinculum version: " << vinculum::GetVersion()
              << std::endl;
    std::cout << "2 + 3 = " << vinculum::Add(2, 3) << std::endl;
    return 0;
}
