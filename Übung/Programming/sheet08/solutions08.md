# 2
The SVM boundary stays identical, because points with 𝛼𝑖 =0
satisfy 𝑦𝑖⁢𝑓⁡(𝒙𝑖) ≥1
with zero slack and do not enter the KKT optimum; in kernel ridge regression, almost all points have non-zero 𝛼𝑖.

# 4
ˆ
𝑏
>𝑏
, expanding the +1
region (shifting the boundary toward class −1
), because each positive bounded support vector satisfies 𝑦𝑖⁢𝑓⁡(𝒙𝑖) =1 −𝜉𝑖
and adds 𝑏 +𝜉𝑖 >𝑏
to the average.

# 6
𝐾
approaches the identity matrix, so almost every training point becomes a support vector: training accuracy approaches 100%, while test accuracy drops toward majority-class guessing because test points sit far from every bump.

# 7
The margin 1/‖𝒘‖
becomes wider and more points become bounded support vectors, because slack violations cost very little compared to
1
2
⁢‖𝒘‖2
, so the SVM prefers a smaller ‖𝒘‖
even if many points fall inside the margin.