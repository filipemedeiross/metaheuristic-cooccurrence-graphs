#ifndef KMEDOIDS_H
#define KMEDOIDS_H

#include <vector>
#include "medoids.h"
#include "../pmedian/instance.h"

std::vector <Medoids> kmedoids (const Instance&, int = 10, int = 5);

#endif