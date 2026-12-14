# Replication Report

## the-coefficient-of-y-in-the-recovered-dx
the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10 (i.e. sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: 9.268985860296546 on data the harness generated, whose coefficient was 9.268402385823538 and not necessarily the paper's (discrepancy 0.0005834744730073282). Evidence: report/main.md#the-coefficient-of-y-in-the-recovered-dx

## the-coefficient-of-x-in-the-recovered-dx
the coefficient of x in the recovered dx/dt equation for the Lorenz system equals -10 (i.e. -sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -10.581075967711891 on data the harness generated, whose coefficient was -10.580655378135633 and not necessarily the paper's (discrepancy 0.00042058957625812354). Evidence: report/main.md#the-coefficient-of-x-in-the-recovered-dx

## the-coefficient-of-xz-in-the-recovered-d
the coefficient of xz in the recovered dy/dt equation for the Lorenz system equals -1 (representing term p-z where rho=28, but specifically the coefficient of the xz term is -1), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -0.9999118898932154 on data the harness generated, whose coefficient was -1.0 and not necessarily the paper's (discrepancy 8.811010678455578e-05). Evidence: report/main.md#the-coefficient-of-xz-in-the-recovered-d

## the-coefficient-of-z-in-the-recovered-dz
the coefficient of z in the recovered dz/dt equation for the Lorenz system equals -2.6665 (i.e. -beta where beta=8/3), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -2.7935974647307114 on data the harness generated, whose coefficient was -2.7937382215723043 and not necessarily the paper's (discrepancy 0.00014075684159298163). Evidence: report/main.md#the-coefficient-of-z-in-the-recovered-dz

## logistic-map-mu-x-coefficient
the coefficient of the mu*x term in the recovered logistic map equation equals 1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: 1.0000007285739347 (discrepancy 7.285739347384634e-07). Evidence: report/main.md#logistic-map-mu-x-coefficient

## logistic-map-mu-x2-coefficient
the coefficient of the mu*x^2 term in the recovered logistic map equation equals -1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: -1.0000013347852934 (discrepancy 1.3347852934053606e-06). Evidence: report/main.md#logistic-map-mu-x2-coefficient
