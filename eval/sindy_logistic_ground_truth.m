% Phase 3 ground-truth driver for the SINDy logistic-map targets.
% Not part of dynamicslab/sindy-original-example (papers/sindy/repo/) —
% lives outside the reference repo so that directory stays an untouched,
% off-limits copy of the paper's own code. Runs the repo's own data
% generation and sparse-regression (utils/poolData.m, verbatim algorithm
% from EX04a_LogisticMap.m) through Octave, headless (no figures), and
% prints the two coefficients docs/ARCHITECTURE.md's SINDy targets claim:
% Xi(5,1) is the mu*x coefficient, Xi(8,1) is the mu*x^2 coefficient
% (poolData(x,2,5,0)'s column order: 1=const,2=x,3=r,4=x^2,5=x*r,6=r^2,
% 7=x^3,8=x^2*r,9=x*r^2,10=r^3,...).
%
% Usage: octave --no-gui --eval "run('sindy_logistic_ground_truth.m')"
% from a cwd where addpath below resolves, or pass REPO_UTILS_PATH as an
% Octave variable pre-set by the caller.
if !exist('REPO_UTILS_PATH', 'var')
    error('REPO_UTILS_PATH must be set before running this script');
end
addpath(REPO_UTILS_PATH);

rand('seed', 0);
randn('seed', 0);

N = 1000;
eps = 0.01;
x = [];
dx = [];
for r = [2.5 2.75 3 3.25 3.5 3.75 3.8 3.85 3.9 3.95];
    xt(1,1) = .5;
    xt(1,2) = r;
    for k=2:N;
        xt(k,1) = r*xt(k-1,1)*(1-xt(k-1,1)) + eps*randn;
        xt(k,1) = min(xt(k,1),1);
        xt(k,1) = max(xt(k,1),0);
        xt(k,2) = r;
    end
    x = [x; xt(1:end-1,:)];
    dx = [dx; xt(2:end,:)];
end

Theta = poolData(x,2,5,0);

Xi = Theta\dx;
for k=1:5
    posinds = find(abs(Xi)<.5);
    Xi(posinds)=0;
    for ind = 1:2
        Xitemp = Xi(:,ind);
        posinds = find(abs(Xitemp)>=.5);
        Xi(posinds,ind) = Theta(:,posinds)\dx(:,ind);
    end
    XiD = Xi;
end

printf("mu_x_coefficient=%.10f\n", XiD(5,1));
printf("mu_x2_coefficient=%.10f\n", XiD(8,1));
printf("recon_error=%.10e\n", norm(Theta*XiD - dx)/norm(dx));
