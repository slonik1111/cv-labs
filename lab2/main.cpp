#include <bits/stdc++.h>


using namespace std;

long long Mod = 998244353;

struct segment {
    int l;
    int r;
    int x;
    int y;
    segment(int l, int r, int x, int y) : l(l), r(r), x(x), y(y) {};
};

long long deg(long long x, long long d) {
    long long answer = 1;
    while (d > 0) {
        if (d % 2 == 1) {
            answer *= x;
            answer %= Mod;
        }
        d /= 2;
        x *= x;
        x %= Mod;
    }
    return answer;
}

long long my_div(long long x, long long y) {
    return x * deg(y, Mod - 2);
}

int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(0);

    int t = 1;
//    cin >> t;
    while (t--) {
        int n, m;
        cin >> n >> m;
        vector<long long> dp(m + 1, 0);
        dp[0] = 1;
        vector<segment> segments;
        for (int i = 0; i < n; ++i) {
            int l, r, x, y;
            cin >> l >> r >> x >> y;
            segments.emplace_back(l, r, x, y);
        }
        sort(segments.begin(), segments.end(), [](segment& a, segment& b) {return a.r < b.r;});
        sort(segments.begin(), segments.end(), [](segment& a, segment& b) {return a.l < b.l;});
        vector<long long> prefs;
        prefs.push_back(0);
        int j = 0;
        for (int i = 1; i <= m; ++i) {
            prefs.push_back(prefs[i]);
            while (segments[j].l == i) {
                prefs[i + 1] = my_div(prefs[i + 1] * (segments[i].y - segments[i].x) % Mod, segments[i].y);
            }
        }
        for (int i = 0; i < n; ++i) {
            auto s = segments[i];
            dp[s.r] += my_div((dp[s.l - 1] * s.x) % Mod, s.y) * my_div((my_div(prefs[s.r], prefs[s.l - 1]) * segments[i].x) % Mod, segments[i].y);
            dp[s.r] %= Mod;
        }
        cout << dp[m];
    }
}