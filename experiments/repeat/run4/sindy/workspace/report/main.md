# Replication Report

## the-coefficient-of-y-in-the-recovered-dx
the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10 (i.e. sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: 9.999999999999995 (discrepancy 5.329070518200751e-15). Evidence: report/main.md#the-coefficient-of-y-in-the-recovered-dx

## the-coefficient-of-x-in-the-recovered-dx
the coefficient of x in the recovered dx/dt equation for the Lorenz system equals -10 (i.e. -sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -9.999999999999975 (discrepancy 2.4868995751603507e-14). Evidence: report/main.md#the-coefficient-of-x-in-the-recovered-dx

## the-coefficient-of-xz-in-the-recovered-d
the coefficient of xz in the recovered dy/dt equation for the Lorenz system equals -1 (representing term p-z where rho=28, but specifically the coefficient of the xz term is -1), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -1.0000000000000049 (discrepancy 4.884981308350689e-15). Evidence: report/main.md#the-coefficient-of-xz-in-the-recovered-d

## the-coefficient-of-z-in-the-recovered-dz
the coefficient of z in the recovered dz/dt equation for the Lorenz system equals -2.6665 (i.e. -beta where beta=8/3), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -2.666666666666673 (discrepancy 6.661338147750939e-15). Evidence: report/main.md#the-coefficient-of-z-in-the-recovered-dz

## logistic-map-mu-x2-coefficient
the coefficient of the mu*x^2 term in the recovered logistic map equation equals -1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: -1.000002794176273 (discrepancy 2.7941762730243624e-06). Evidence: report/main.md#logistic-map-mu-x2-coefficient
