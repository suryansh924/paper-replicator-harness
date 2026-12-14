# Replication Report

## the-coefficient-of-y-in-the-recovered-dx
the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10 (i.e. sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: 10.000000000000021 (discrepancy 2.1316282072803006e-14). Evidence: report/main.md#the-coefficient-of-y-in-the-recovered-dx

## the-coefficient-of-x-in-the-recovered-dx
the coefficient of x in the recovered dx/dt equation for the Lorenz system equals -10 (i.e. -sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -9.999999999999998 (discrepancy 1.7763568394002505e-15). Evidence: report/main.md#the-coefficient-of-x-in-the-recovered-dx

## the-coefficient-of-xz-in-the-recovered-d
the coefficient of xz in the recovered dy/dt equation for the Lorenz system equals -1 (representing term p-z where rho=28, but specifically the coefficient of the xz term is -1), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -0.9999999999999992 (discrepancy 7.771561172376096e-16). Evidence: report/main.md#the-coefficient-of-xz-in-the-recovered-d

## the-coefficient-of-z-in-the-recovered-dz
the coefficient of z in the recovered dz/dt equation for the Lorenz system equals -2.6665 (i.e. -beta where beta=8/3), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -2.6666666666666576 (discrepancy 8.881784197001252e-15). Evidence: report/main.md#the-coefficient-of-z-in-the-recovered-dz

## logistic-map-mu-x2-coefficient
the coefficient of the mu*x^2 term in the recovered logistic map equation equals -1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: -1.000002340430474 (discrepancy 2.3404304740903825e-06). Evidence: report/main.md#logistic-map-mu-x2-coefficient
