# Is Blue Archive's New Recruitment System Really Harmful to Players?

> Category: Blue Archive

The recruitment changes announced during the recent summer-event livestream caused a major uproar.

The short version: compared with the old system, the new one has both a lower expected pull count and a lower variance.

So does that mean it is good for players...?

## I. Recruitment: Past and Future

**New system:** Every pull adds 1 Charge (CG). At 100 CG, a three-star student is guaranteed, with a 50% chance that the student is the featured Pick Up (UP). At 200 CG, the featured student is guaranteed. Obtaining the current banner's UP at any time immediately resets the corresponding CG. CG is shared by banners of the same type and does not expire.

“Same type” distinguishes only **regular banners** from **limited banners (including FES)**.

![Japanese notice: discontinuation of Call Points](bilibili-article-assets/announcement-1.jpg)

*Please refer to a translation of the official notice.*

![Japanese notice: recruitment and Charge rules](bilibili-article-assets/announcement-2.jpg)

**Old system:** Each recruitment earned one Call Point (CP). At 200 CP, the player could exchange them for an additional student.

Under both systems, the base rate for a featured student is 0.7% (0.007). Blue Archive's usual two-UP format can very occasionally produce the featured student from the other banner, but this is rare and does not affect pity, so it is ignored here.

## II. Statistics

This section is fairly technical. For the results, skip to [Section III](#iii-statistical-conclusions).

Let

$$
p=0.007,\qquad q=1-p=0.993.
$$

Here, $q^n$ is the probability of failing to obtain the target in $n$ consecutive pulls. For a positive integer-valued pull count $T$:

$$
E[T]=\sum_{n=0}^{\infty}P(T>n),\qquad
E[T^2]=\sum_{n=0}^{\infty}(2n+1)P(T>n)
$$

$$
\operatorname{Var}(T)=E[T^2]-E[T]^2.
$$

### Old rules

For the first UP, $T_1$ is a geometric distribution with success probability $p$, truncated at pull 200:

$$
P(T_1>n)=q^n,\qquad 0\le n\le199.
$$

Thus:

$$
E[T_1]=\sum_{n=0}^{199}q^n=\frac{1-q^{200}}p=107.802007
$$

$$
E[T_1^2]=\sum_{n=0}^{199}(2n+1)q^n=16670.716831
$$

$$
\operatorname{Var}(T_1)\approx5049.444.
$$

Before pull 200, obtaining two UPs requires at least two natural successes:

$$
P(T_2>n)=q^n+npq^{n-1},\qquad0\le n\le199.
$$

The two terms represent zero successes and exactly one success. After the exchange at pull 200, the only way to still lack two UPs is to have had no natural success:

$$
P(T_2>n)=q^n,\qquad200\le n\le399.
$$

Two UPs are guaranteed by pull 400. Therefore:

$$
E[T_2]=\sum_{n=0}^{199}(q^n+npq^{n-1})+\sum_{n=200}^{399}q^n
=192.633959
$$

$$
E[T_2^2]=\sum_{n=0}^{199}(2n+1)(q^n+npq^{n-1})
+\sum_{n=200}^{399}(2n+1)q^n
=44973.267257
$$

$$
\operatorname{Var}(T_2)=7865.425216.
$$

### New rules

Pity resets whenever the target is obtained. The two banners therefore form two independent, identically distributed cycles:

$$
T_2=X_1+X_2.
$$

The single-banner probability mass function is:

$$
P(X=k)=
\begin{cases}
pq^{k-1}, & 1\le k\le99\\
0.5q^{99}, & k=100\\
0.5pq^{k-2}, & 101\le k\le199\\
0.5q^{198}, & k=200
\end{cases}
$$

Its survival probability is:

$$
P(X>n)=
\begin{cases}
q^n, & 0\le n\le99\\
0.5q^{n-1}, & 100\le n\le199\\
0, & n\ge200.
\end{cases}
$$

Therefore:

$$
E[X]=\sum_{n=0}^{99}q^n+\frac12\sum_{n=100}^{199}q^{n-1}=90.072269
$$

$$
E[T_2]=2E[X]=180.144538.
$$

Also:

$$
E[X^2]=\sum_{n=0}^{99}(2n+1)q^n+\frac12\sum_{n=100}^{199}(2n+1)q^{n-1}
=11557.661761
$$

$$
\operatorname{Var}(X)=3444.648118,\qquad
\operatorname{Var}(T_2)=2\operatorname{Var}(X)=6889.296236.
$$

### Key pull counts

Under the old rules, at 100 pulls:

$$
P_0=q^{100},\qquad P_1=100pq^{99},\qquad
P_2=1-q^{100}-100pq^{99}.
$$

After the exchange at 200 pulls:

$$
P_1=q^{200},\qquad P_2=1-q^{200}.
$$

At 300 pulls:

$$
P_1=q^{300},\qquad P_2=1-q^{300}.
$$

Two UPs are guaranteed at 400 pulls.

For the new rules, define the single-banner CDF:

$$
F(t)=P(X\le t).
$$

The cumulative probability of obtaining two UPs is the convolution:

$$
P_2(n)=P(T_2\le n)=\sum_{k=1}^{200}P(X=k)F(n-k).
$$

Then:

$$
P_0(n)=P(X>n),\qquad P_1(n)=1-P_0(n)-P_2(n).
$$

For example:

$$
P_2(200)=0.640898,\qquad P_1(200)=0.359102.
$$

At 100 pulls:

$$
P_2(100)=1-q^{100}-100pq^{99}=0.155436.
$$

Both UPs must come from the base-rate portion of their respective first 99 pulls.

### Results at key points

| Rules | Pulls | 0 UP | 1 UP | 2 UP |
|---|---:|---:|---:|---:|
| Old | 100 | 49.5364% | 34.9200% | 15.5436% |
| Old | 200 | 0% | 24.5386% | 75.4614% |
| Old | 300 | 0% | 12.1555% | 87.8445% |
| Old | 400 | 0% | 0% | 100% |
| New | 100 | 24.9428% | 59.5136% | 15.5436% |
| New | 200 | 0% | 35.9102% | 64.0898% |
| New | 300 | 0% | 5.2544% | 94.7456% |
| New | 400 | 0% | 0% | 100% |

## III. Statistical Conclusions

- Old rules: expected pulls are 107.8 for 1 UP and 192.6 for 2 UPs; variances are 5049.4 and 7865.4.
- New rules: expected pulls are 90.0 for 1 UP and 180.1 for 2 UPs; variances are 3444.6 and 6889.3.

Under the new rules, the probability of needing all 400 pulls to obtain both UPs is about 1.5%, far below the old system's roughly 6%.

| Rules | UPs | Variance | Std. dev. | Q25 | Q50 | Q75 |
|---|---:|---:|---:|---:|---:|---:|
| Old | 1 | 5049.444 | 71.059 | 41 | 99 | 198 |
| Old | 2 | 7865.425 | 88.687 | 138 | 200 | 200 |
| New | 1 | 3444.648 | 58.691 | 41 | 99 | 100 |
| New | 2 | 6889.296 | 83.002 | 117 | 175 | 234 |

Q means quantile. Q25 is the maximum number of pulls needed by the luckiest 25% of players; Q50 is the median; Q75 is the minimum number needed by the unluckiest 25%.

The full distributions were calculated and plotted with NumPy and Matplotlib.

![Old-vs-new comparison: no UP obtained](bilibili-article-assets/probability-0-up.png)

*No UP obtained.*

![Old-vs-new comparison: exactly one UP](bilibili-article-assets/probability-1-up.png)

*Exactly one UP obtained.*

![Old-vs-new comparison: both UPs obtained](bilibili-article-assets/probability-2-up.png)

*Both UPs obtained.*

![All old and new probabilities](bilibili-article-assets/all-probabilities.png)

*All old and new probabilities overlaid.*

![Probability mass function under the new rules](bilibili-article-assets/probability-mass-function.png)

*New-rule probability mass function: the probability associated with each pull.*

In short, under the new system the probability of obtaining both UPs rises more smoothly, with a lower variance and a lower expectation. Overall, the new system benefits players... or does it?

## IV. Beyond the Statistics

I once believed science and technology could solve every problem. Reality taught me a blunt lesson: whenever people are involved, you must account for people - and people are neither rational nor scientific.

### The disappearance of a standard strategy

Players usually set expectations and budgets before pulling. Under the old rules, 200 pulls was unquestionably the sweet spot: it offered nearly a 74.5% chance of obtaining both UPs. Two hundred pulls also matched the game's rate of resource acquisition, giving low-spending players a realistic opportunity to obtain students they liked.

That sweet spot no longer exists. Habits are disrupted, but more importantly, **players must prepare more pulls than before if they want a reasonably safe chance of obtaining both UPs.**

This places considerable pressure on low spenders, even though there is a good chance those extra pulls will never be needed. The jump at 200 pulls under the old system is obvious in the chart.

### The disappearance of excess value

Two hundred pulls was not merely a common planning point; it offered the greatest excess value in the entire system. The compensation for losing that value is spread across every other part of the curve. The players who depended on it most can now benefit only if they happen to be lucky.

### NEXON / YOSTAR's real motivation

Developers and publishers do not care about player psychology or excess value as such. They care whether paying players are more willing to spend.

Under the old rules, a significant share of revenue came from the unlucky 10% who needed more than 300 pulls. If those players also had the money, they contributed substantial revenue. In other words, revenue depended on the intersection of “very unlucky” and “able to pay.”

The new system pushes a sizable share of players above 200 pulls. A probability similar to the old 74.5% is reached at around 240 pulls, but once a player passes 200 without success, that sunk cost cannot be recovered.

**This strongly encourages previously low-spending players to spend.**

Revenue under the new system is therefore broader and smoother. The intersection of “very unlucky” and “wealthy” becomes smaller, but players who are “somewhat unlucky” and “somewhat able to pay” can fill the gap. At the same time, the sharply reduced chance of needing 300 to 400 pulls improves the experience of heavy spenders and lowers the overall variance.

**Statistics will not tell you that this lower variance matters less to ordinary players.**

Otherwise, it is difficult to explain why a company would accept a banner system that, over the long term, requires fewer pulls, consumes fewer resources, and creates less demand for spending.

There is, however, another possible explanation. If NEXON / YOSTAR withdraws the change, players will no longer be able to challenge the previously high-revenue system, while the developer and publisher can cultivate a player-friendly image.

## V. Final Conclusion

Does the new recruitment system benefit players? Perhaps. Statistics, at least, says it does.

Is it harmful? That is also hard to say. But a mechanism on which players had relied has genuinely disappeared.

The companies announced the adjustment without research, regard for player experience, or any transition period. They should therefore not blame players for directing their anger at NEXON / YOSTAR - even if the companies themselves were under pressure from elsewhere.

## Closing Note

As someone who has played Blue Archive since 2023, I have lived through countless controversies. Sadly, player demands rarely prevail. In any game, outrage seldom forces a developer or publisher to change course.

Still, we can learn from the few successful examples. And we still have a development team that loves the game, even though it now faces pressure from Electronic Arts executives and from every player in the comments.

The Python scripts and complete analysis are available on [GitHub](https://github.com/1942ILSX/BAGacha2.0).

**Tags:** #Gacha #BlueArchive #ba #BannerRuleChanges #MobileGames #BlueArchiveSummerEvent
