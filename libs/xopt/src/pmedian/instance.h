#ifndef INSTANCE_H
#define INSTANCE_H

#include <vector>
#include <string>

using namespace std;

class Instance {
    int n;
    int p;
    vector <vector <int>> dist;

    public:
        static const int INF;

        Instance ();
        Instance (const string& filename);
        Instance (vector <vector <int>> assignment_costs, int medians);

        bool load (const string& filename);

        void floyd_warshall ();
        void describe       () const;

        int get_n         () const { return                            n ; }
        int get_p         () const { return                            p ; }
        int get_n_origins () const { return static_cast<int>(dist.size()); }

        int operator () (int i, int j) const { return dist[i][j]; }
};

#endif