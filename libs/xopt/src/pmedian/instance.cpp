#include <iostream>
#include <fstream>
#include <iomanip>
#include <utility>
#include <stdexcept>
#include "instance.h"

using namespace std;

const int Instance::INF = 1e9;

Instance::Instance () : n(0), p(0) {}

Instance::Instance (const string& filename) : Instance() {
    if (!load(filename))
        cerr << "Error loading file: " << filename << endl;

    floyd_warshall();
}

Instance::Instance (vector <vector <int>> assignment_costs, int medians)
    : n   (assignment_costs.empty() ? 0 : static_cast<int>(assignment_costs.front().size())),
      p   (medians                                                                         ),
      dist(std::move(assignment_costs)                                                     )
{
    if (p < 1 || p > n)
        throw invalid_argument("p must be between one and the number of candidates.");

    for (const auto& row : dist) {
        if (static_cast<int>(row.size()) != n)
            throw invalid_argument("All origins must have the same candidate columns.");

        for (int cost : row)
            if (cost < 0 || cost >= INF)
                throw invalid_argument("Assignment costs must be nonnegative and below INF.");
    }
}

bool Instance::load (const string& filename) {
    int m;
    int i, e;
    int u, v, c;

    ifstream file(filename);
    if (!file.is_open())
        return false;

    file >> n >> m >> p;

    dist.assign(n, vector<int> (n, INF));
    for (i = 0; i < n; i++)
        dist[i][i] = 0;

    for (e = 0; e < m; e++) {
        file >> u >> v >> c;

        u--; v--;
        dist[u][v] = c;
        dist[v][u] = c;
    }

    file.close();

    return true;
}

void Instance::floyd_warshall () {
    if (get_n_origins() != n)
        throw logic_error("Floyd-Warshall requires a square graph.");

    int k, i, j;

    for (k = 0; k < n; k++)
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
                if (dist[i][j] > dist[i][k] + dist[k][j])
                    dist[i][j] = dist[i][k] + dist[k][j];
}

void Instance::describe () const {
    int i, j;

    cout << "Number of vertices: " << n << endl;
    cout << "Number of medians: "  << p << endl;

    cout << (get_n_origins() == n ? "Shortest distance matrix:" : "Assignment cost matrix:") << endl;

    for (i = 0; i < get_n_origins(); i++) {
        for (j = 0; j < n; j++)
            if (dist[i][j] >= INF / 2)
                cout << setw(4) << "INF";
            else
                cout << setw(4) << dist[i][j];

        cout << endl;
    }
}