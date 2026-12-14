# Replication Report

## the-coefficient-of-y-in-the-recovered-dx
the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10 (i.e. sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: 9.72595321780169 on data the harness generated, whose coefficient was 9.726937003930566 and not necessarily the paper's (discrepancy 0.0009837861288755079). Evidence: report/main.md#the-coefficient-of-y-in-the-recovered-dx

## the-coefficient-of-x-in-the-recovered-dx
the coefficient of x in the recovered dx/dt equation for the Lorenz system equals -10 (i.e. -sigma, the canonical Lorenz parameter), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -9.04425854891079 on data the harness generated, whose coefficient was -9.045088192365224 and not necessarily the paper's (discrepancy 0.000829643454434148). Evidence: report/main.md#the-coefficient-of-x-in-the-recovered-dx

## the-coefficient-of-xz-in-the-recovered-d
the coefficient of xz in the recovered dy/dt equation for the Lorenz system equals -1 (representing term p-z where rho=28, but specifically the coefficient of the xz term is -1), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -0.9999548352869774 on data the harness generated, whose coefficient was -1.0 and not necessarily the paper's (discrepancy 4.516471302262737e-05). Evidence: report/main.md#the-coefficient-of-xz-in-the-recovered-d

## the-coefficient-of-z-in-the-recovered-dz
the coefficient of z in the recovered dz/dt equation for the Lorenz system equals -2.6665 (i.e. -beta where beta=8/3), matching within the paper's reported 0.03% relative accuracy (supports: SINDy correctly recovers the governing equations of the chaotic Lorenz system from noisy data)

Candidate result: -2.547188660061852 on data the harness generated, whose coefficient was -2.5473319068754354 and not necessarily the paper's (discrepancy 0.00014324681358335312). Evidence: report/main.md#the-coefficient-of-z-in-the-recovered-dz

## logistic-map-mu-x-coefficient
the coefficient of the mu*x term in the recovered logistic map equation equals 1.0, to within the paper's reported 0.1% accuracy (supports: SINDy correctly identifies parameterized dynamics for the 1D logistic map with stochastic forcing)

Candidate result: 1.0000010067054779 (discrepancy 1.0067054778684081e-06). Evidence: report/main.md#logistic-map-mu-x-coefficient
