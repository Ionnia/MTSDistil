# Проверка качества полной CE Q8/Q8

Общие условия для модели и контроля CE F16/F16 — 225 визуальных токенов, кэш отключён, одинаковый Markdown. Допуски по числу правок округлены вниз, по точным формулам вверх. Числа получены [скриптом](check_quality.py) из [сохранённых запусков](../hw2/precision/trained/).

## Публичный тест

| Критерий | Факт | Порог | Разрыв до цели |
|---|---:|---:|---:|
| Текст, правки | 158/1039 = 15.21% | ≤ 155 | 3 |
| Смешанные | нет строк | ≤ 25% | неизвестно |
| Текст к CE F16, правки | -1 (-0.10 п.п.) | ≤ +10 | 0 |
| Точные формулы | 6/24 = 25.00% | ≥ 20 | 14 |

Различных ответов у CE F16 и CE Q8 — 3 из 48.
Идентификаторы расхождений — `mw-000a4e8ca49c5a1c`, `ru-2805-1`, `ru-2825-1`.
На публичном тесте в [режиме с кэшем](session/test/summary.json) обе модели повторили свои ответы без кэша. Пороги и разрывы для них те же.
При исключении по одной из 8 школьных страниц CER текста составляет 14.37%–16.63%. Это проверка чувствительности.

### Все несовпадения формул CE Q8

Метка указывает проверенное различие в записи. Остальные случаи требуют сверки с оригиналом. Ни одной дополнительной строки в точные совпадения не засчитываю.

| Строка | Эталон | Ответ | Различие |
|---|---|---|---|
| `mw-000a4e8ca49c5a1c` | `$(x-y)/sqrt(2)$` | `$x-y/sqrt(z)$` | сверить |
| `mw-0017bb5822bcba69` | `$P=P(C(Z))$` | `$P=P(c(z))$` | регистр |
| `mw-00386113d577085b` | `$\langle a_{0},a_{1},...\rangle\in R^{\omega}$` | `$\langle a_{0},a_{1},...7\in R^{n}$` | сверить |
| `mw-003ca9082c7047d3` | `$\partial_{i}f=\frac{\partial f}{\partial\xi^{i}}:=\frac{\partial\overline{f}}{\partial\xi^{i}}$` | `$\partial_{i}=\frac{\partial^{i}}{\partial{z}^{i}}=\frac{\partial{f}}{\partial{z}^{i}}$` | сверить |
| `mw-004fc8d3f626f1d9` | `$\delta_{j,j_{1}}\delta_{m,m_{1}}$` | `$\delta_{j,j\in\Delta_{m,m_{1}}}$` | сверить |
| `mw-0052b8e13b5f4a36` | `$w(\neg\theta)=F_{\neg}(w(\theta))$` | `$\omega(-\theta)=F_{\omega}(w(\theta))$` | сверить |
| `mw-00692074bbc0f678` | `$t\longrightarrow F(t,t_{0},x)$` | `$+>f(t,t_{0},x)$` | сверить |
| `mw-006badbfc63bbd21` | `$p=(p_{x},p_{y},p_{z})$` | `$P=(p_{x},p_{y},p_{z})$` | регистр |
| `mw-0082d4aa943b9f8c` | `$\|\frac{d^{2}y}{dx^{2}}\|\approx\frac{1}{R}$` | `$\|a_{x}^{2}\|^{2}\approx\frac{1}{R}$` | сверить |
| `mw-0083f66ddd05c46c` | `$m_{i,j}=x^{i}\cdot x^{j}$` | `$m_{ij}=x_{i}^{j}x_{j}^{i}$` | сверить |
| `mw-0090db2a639b5c98` | `$S_{ijk}\rightarrow S_{ij}(\omega_{k})$` | `$S_{ij}k\rightarrow S_{ij}(wk)$` | сверить |
| `mw-00915f0ffe17930e` | `$(g^{a}modp,g,p)$` | `$(g^{a}\mod{p,p})$` | сверить |
| `mw-009fb93aab47d6f5` | `$\{f_{X}(\cdot;\theta)\|\theta\in\Theta\}$` | `$\{f_{X(\cdot;\theta)}\|\theta\in\Theta\}$` | сверить |
| `mw-00ba90fe7f71d8c6` | `$\Omega((logn)/n^{2})$` | `$S^{2}((\partial_{y}n)^{2})$` | сверить |
| `mw-00c46c9b07b39bb7` | `$l_{n}=kl_{n}\cdot\frac{b_{n}}{b_{a}}\cdot\frac{s_{n}}{s_{a}}$` | `$\theta_{h}=k\theta_{a}\cdot\frac{b_{a}}{P_{a}}\cdot\frac{S_{h}}{S_{q}}$` | сверить |
| `mw-00d4fc6636cbf2d9` | `$\tilde{g}_{n}=[\begin{matrix}g_{n}\\ \gamma_{n}\end{matrix}]$` | `$\hat{g}_{n}=[\begin{matrix}\hat{g}_{n}\\ \hat{g}_{n}\end{matrix}]$` | сверить |
| `mw-00db5331b85f4d47` | `$N=\|V\|$` | `$N=[V]$` | сверить |
| `mw-00fcddfee1ebfee6` | `$2sin(x/2)$` | `$2\sin(x/2)$` | `\sin` |

## Личные страницы

| Критерий | Факт | Порог | Разрыв до цели |
|---|---:|---:|---:|
| Текст, правки | 101/931 = 10.85% | ≤ 139 | 0 |
| Смешанные, правки | 273/1154 = 23.66% | ≤ 288 | 0 |
| Текст к CE F16, правки | +5 (+0.54 п.п.) | ≤ +9 | 0 |
| Точные формулы | 0/38 = 0.00% | ≥ 31 | 31 |

Различных ответов у CE F16 и CE Q8 — 3 из 101.
Идентификаторы расхождений — `formula/teorverdemishev-p01-020.png`, `mixed/geometry-p01-003.png`, `text/timeseries-p01-024.png`.
На [личных строках с кэшем](session/retro/summary.json) CE Q8 повторила свои ответы без кэша. Относительное сравнение с CE F16 на этом наборе проведено без кэша.

### Все несовпадения формул CE Q8

Метка указывает проверенное различие в записи. Остальные случаи требуют сверки с оригиналом. Ни одной дополнительной строки в точные совпадения не засчитываю.

| Строка | Эталон | Ответ | Различие |
|---|---|---|---|
| `geometry-p01-001` | `$\angle C = 180^\circ - \angle A - \angle B = 180^\circ - 120^\circ = 60^\circ$` | `$\angle C=180^{\circ}-\angle A-\angle B=180-120^{\circ}=60^{\circ}$` | сверить |
| `geometry-p01-002` | `$\angle ACD = \angle DCB = 60^\circ / 2 = 30^\circ$` | `$\angle ACD=\angle DCB=60^{0}/2=30^{0}$` | сверить |
| `geometry-p01-006` | `$\angle A = \arcsin{\frac{6}{10}}$` | `$\angle A=arc\sin\frac{6}{10}$` | сверить |
| `geometry-p01-007` | `$S = \frac{1}{2}ab = \frac{1}{2}h\cdot c$` | `$S=\frac{1}{2}ab=\frac{1}{2}h.c$` | сверить |
| `geometry-p01-008` | `$\frac{1}{2}ab = \frac{1}{2}hc$` | `$\frac{1}{2}ab=\frac{1}{2}hc$` | пробелы около знаков |
| `geometry-p01-009` | `$ab = hc$` | `$ab=hc$` | пробелы около знаков |
| `geometry-p01-010` | `$\triangle AHC \sim \triangle ACB$` | `$\Delta AHC\sim\Delta ACB$` | сверить |
| `geometry-p01-013` | `$x < 7 < x + 4$` | `$x<4<x+4$` | сверить |
| `geometry-p01-014` | `$7 < x + 4 \Rightarrow x > 3 \Rightarrow 3 < x < 7$` | `$4<x+4\Rightarrow x>3\Rightarrow3<x<7$` | сверить |
| `geometry-p01-015` | `$EO = \frac{1}{2}BC = \frac{1}{2}x$` | `$EO=\frac{1}{2}BC=\frac{1}{2}x$` | пробелы около знаков |
| `geometry-p01-016` | `$OF = \frac{1}{2}AD = \frac{1}{2}(x+4)$` | `$OF=\frac{1}{2}AD=\frac{1}{2}(x+4)$` | пробелы около знаков |
| `geometry-p01-017` | `$EO + OF = 7$` | `$EO+OF=7$` | пробелы около знаков |
| `geometry-p01-022` | `$\angle AOD = 2\alpha$` | `$\angle AOD=2\angle$` | сверить |
| `geometry-p01-024` | `$\angle DOB = 2\beta$` | `$\angle DOB=\angle\beta$` | сверить |
| `geometry-p01-026` | `$\alpha + \beta = 55^\circ$` | `$\alpha+\beta=55^{\circ}$` | сверить |
| `geometry-p01-027` | `$\angle BOC = 2\angle CAB = 50^\circ$` | `$\angle BOC=2\angle CAB=50^{\circ}$` | сверить |
| `geometry-p01-031` | `$BE = BC - EC = 18 - 6 = 12$` | `$BE=BC-EC=18-6=12$` | пробелы около знаков |
| `teorverdemishev-p01-006` | `$\Omega = \{HH, HT, TH, TT\}$` | `$\Omega=\{HH,HT,TH,TT\}$` | сверить |
| `teorverdemishev-p01-008` | `$\Omega = \{T, HT, HHT, HHHT, \ldots\}$` | `$\Omega=\{\tau,\mathrm{nt},\mathrm{nt},\mathrm{nnnt},...\}$` | сверить |
| `teorverdemishev-p01-016` | `$X(T) = 1$` | `$X(T)=1$` | пробелы около знаков |
| `teorverdemishev-p01-017` | `$X(HHT) = 3$` | `$X(HNT)=3$` | сверить |
| `teorverdemishev-p01-019` | `$X(HT) = 1$` | `$X(HT)=1$` | пробелы около знаков |
| `teorverdemishev-p01-020` | `$X(TH) = 1$` | `$x(tH)=1$` | сверить |
| `teorverdemishev-p01-021` | `$X(TT) = 2$` | `$x(TT)^{2}=2$` | сверить |
| `teorverdemishev-p01-024` | `$1,\ \forall A \subseteq \Omega \quad P(A) \in [0;1]$` | `1, $\forall A\subseteq\Omega\ P(A)\in[0;1]$` | сверить |
| `teorverdemishev-p01-025` | `$3,\ P(\Omega) = 1$` | `3, $P(\Omega)=1$` | сверить |
| `teorverdemishev-p01-027` | `$P(A\cup B) = P(A) + P(B) - P(A\cap B)$` | `$P(A\cup B)=P(A)+P(B)-P(A\cap B)$` | пробелы около знаков |
| `teorverdemishev-p01-028` | `$S = \frac{0{,}7}{0{,}09} = \frac{7}{0{,}9}$` | `$S^{2}\frac{OM}{0109}^{2}=\frac{4}{019}$` | сверить |
| `teorverdemishev-p01-033` | `$P(TT) = 0{,}09$` | `$P(TT)=0.09$` | сверить |
| `teorverdemishev-p01-034` | `$P(HT) = P(TH) = 0{,}21$` | `$P(HT)=P(TH)=0.21$` | сверить |
| `teorverdemishev-p01-035` | `$P(HH) = 0{,}49$` | `$P(HH)=0.49$` | сверить |
| `teorverdemishev-p01-038` | `$P(H^k T) = 0{,}7^k \cdot 0{,}3$` | `$P(H^{k}T)=0.4^{k}.0.3$` | сверить |
| `teorverdemishev-p01-039` | `$S = 1\cdot 0{,}7 + 2\cdot 0{,}7^2 + 3\cdot 0{,}7^3 + \ldots$` | `$S=1.0.7+2.0.7^{2}+3.0.7^{3}+...$` | сверить |
| `timeseries-p01-022` | `$C_k = \frac{1}{n}\sum_{t=k+1}^{n}(y_t-\bar{y})(y_{t-k}-\bar{y}),\quad r_k = \frac{C_k}{C_0}$` | `$c_{k}=\frac{1}{n}\sum_{t=k+1}^{n}(y_{t}-\bar{y})(y_{t-k}-\bar{y})$, $r_{k}=\frac{c_{k}}{c_{0}}$` | сверить |
| `timeseries-p01-025` | `$E[y_t]$` | `$E[yt]$` | сверить |
| `timeseries-p01-026` | `$D[y_t]$` | `$[y_{t}]$` | сверить |
| `timeseries-p01-027` | `$\operatorname{Cov}[y_t,y_{t+k}]$` | `$C_{n}[yt,yt+k]$` | сверить |
| `timeseries-p01-031` | `$\hat{y}_t = \frac{1}{w}\sum_{n=1}^{w}y_{t-n*s}$` | `$\hat{y}_{t}=\frac{1}{\omega}\sum_{n=1}^{\omega}yt-nks$` | сверить |
