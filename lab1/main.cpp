#include <bits/stdc++.h>

using namespace std;

int main() {
    int a, b;
    cin >> a >> b;
    unordered_map<int,int> s;
    s[a] = b;
    for (auto in: s) {
        cout << in.first << " " << in.second;
    }
}
