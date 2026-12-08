% Phase 3 ground-truth driver for the SINDy Lorenz targets. Not part of
% dynamicslab/sindy-original-example (papers/sindy/repo/) — lives outside
% the reference repo so that directory stays an untouched, off-limits
% copy of the paper's own code. Runs the repo's own data generation,
% pooling, and sparse regression (EX02_Lorenz.m's algorithm verbatim,
% figures stripped) through Octave and prints the four coefficients
% docs/ARCHITECTURE.md's SINDy Lorenz targets claim. poolData(x,3,5,0)'s
% column order: 1=const,2=x,3=y,4=z,5=x^2,6=xy,7=xz,8=y^2,9=yz,10=z^2,...
%
% Usage: octave-cli --eval "REPO_UTILS_PATH='...'; run('sindy_lorenz_ground_truth.m')"
if !exist('REPO_UTILS_PATH', 'var')
    error('REPO_UTILS_PATH must be set before running this script');
end
addpath(REPO_UTILS_PATH);

polyorder = 5;
usesine = 0;
sigma = 10;
beta = 8/3;
rho = 28;
n = 3;
x0 = [-8; 8; 27];

tspan = [.001:.001:100];
options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
[t,x] = ode45(@(t,x) lorenz(t,x,sigma,beta,rho), tspan, x0, options);

eps = 1;
for i=1:length(x)
    dx(i,:) = lorenz(0,x(i,:),sigma,beta,rho);
end
rand('seed', 0);
randn('seed', 0);
dx = dx + eps*randn(size(dx));

Theta = poolData(x,n,polyorder,usesine);
lambda = 0.025;
Xi = sparsifyDynamics(Theta,dx,lambda,n);

printf("dx_coefficient_of_y=%.10f\n", Xi(3,1));
printf("dx_coefficient_of_x=%.10f\n", Xi(2,1));
printf("dy_coefficient_of_xz=%.10f\n", Xi(7,2));
printf("dz_coefficient_of_z=%.10f\n", Xi(4,3));
