# Replication Report

## the-coefficient-of-y-in-the-recovered-dx
the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10 (i.e. sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: 9.845607429160975 on data the harness generated, whose coefficient was 9.843929521453369 and not necessarily the paper's (discrepancy 0.0016779077076058968). Evidence: report/main.md#the-coefficient-of-y-in-the-recovered-dx

## the-coefficient-of-x-in-the-recovered-dx
the coefficient of x in the recovered dx/dt equation for the Lorenz system equals -10 (i.e. -sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -9.81242999243698 on data the harness generated, whose coefficient was -9.812989867453368 and not necessarily the paper's (discrepancy 0.0005598750163873234). Evidence: report/main.md#the-coefficient-of-x-in-the-recovered-dx

## the-coefficient-of-xz-in-the-recovered-d
the coefficient of xz in the recovered dy/dt equation for the Lorenz system equals -1 (representing term p-z where rho=28, but specifically the coefficient of the xz term is -1), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -0.9998675301539538 on data the harness generated, whose coefficient was -1.0 and not necessarily the paper's (discrepancy 0.0001324698460462015). Evidence: report/main.md#the-coefficient-of-xz-in-the-recovered-d

## the-coefficient-of-z-in-the-recovered-dz
the coefficient of z in the recovered dz/dt equation for the Lorenz system equals -2.6665 (i.e. -beta where beta=8/3), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -2.7212703737038293 on data the harness generated, whose coefficient was -2.721273966338414 and not necessarily the paper's (discrepancy 3.592634584492771e-06). Evidence: report/main.md#the-coefficient-of-z-in-the-recovered-dz

## logistic-map-mu-x-coefficient
the coefficient of the mu*x term in the recovered logistic map equation equals 1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: 0.9999825900925426 (discrepancy 1.7409907457355267e-05). Evidence: report/main.md#logistic-map-mu-x-coefficient

## logistic-map-mu-x2-coefficient
the coefficient of the mu*x^2 term in the recovered logistic map equation equals -1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: -1.000003509917063 (discrepancy 3.5099170629937504e-06). Evidence: report/main.md#logistic-map-mu-x2-coefficient
