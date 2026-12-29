function R = AGV_Theorem1(makePlot)
%AGV_THEOREM1  Model-based mixed H2/H-infinity control of three AGVs.
% Run: R = AGV_Theorem1;      or R = AGV_Theorem1(false); for no figure.
% Only base MATLAB is required. No training data or learning loop is used.
% R.K1(:,:,i) and R.K2(:,:,i) are the gains in mode i. Signs are included.
% R.nash.X(k+1,:) = [e1 r1 e2 r2 mu1_prev mu2_prev] at sample k.
% R.nash.w(k+1,:) = [w0 w1 w2]. R.free uses w = 0 and the same schedule.
% State rows include the terminal point. There are N applied action rows.
% The fixed-point solver can fail for other weights or smaller gamma.
if nargin < 1, makePlot = true; end

%% Plant and protocol, Eqs. (63)-(66)
T = 0.1;
Pi = [0.8 0.2; 0.2 0.8];
A = kron(eye(2), [1 T; 0 1]);
g = [T^2/2; T];
B = kron([-1 0; 1 -1], g);
G = kron([1 -1 0; 0 1 -1], g);

%% Illustrative values. The control penalty R1 = 1 is fixed by Eq. (14).
Qx = diag([4 1 4 1]);
Rmu = 0.1*eye(2);
Q = blkdiag(Qx,Rmu);      % same Q for both modes
gamma = 15;
N = 300; seed = 42; firstMode = 1;
dstar = [2;2];             % desired gaps, m
p0 = [4.2;1.7;0];         % leader, follower 1, follower 2, m
v0 = [1;1;1];             % m/s
muPrev = [0;0];           % m/s^2
xi0 = [reshape([-diff(p0)-dstar, -diff(v0)].',4,1);muPrev];
t = (0:N)'*T;
assert(gamma>0 && min(eig(Q))>0 && all(Pi(:)>=0) && norm(sum(Pi,2)-1)<1e-12);

%% Mode-dependent augmented dynamics, Eq. (9)
Ai = zeros(6,6,2); B1i = zeros(6,1,2); B2i = zeros(6,3,2);
I = eye(2);
for i=1:2
    ei = I(:,i);
    D = I-ei*ei.';
    Ai(:,:,i) = [A B*D; zeros(2,4) D];
    B1i(:,:,i) = [B*ei; ei];
    B2i(:,:,i) = [G; zeros(2,3)];
end

%% Solve the coupled stationary equations of Theorem 1
P1 = zeros(6,6,2); P2 = P1;
tol = 1e-12; maxIt = 5000; history = zeros(maxIt,1);
for it=1:maxIt
    [Y1,Y2] = riccatiStep(P1,P2,Ai,B1i,B2i,Pi,Q,gamma);
    history(it) = max(norm(Y1(:)-P1(:)),norm(Y2(:)-P2(:)));
    P1 = Y1; P2 = Y2;
    if history(it)<tol, break; end
end
assert(history(it)<tol,'The Riccati solver did not converge.');
history = history(1:it);
[~,~,K1,K2] = riccatiStep(P1,P2,Ai,B1i,B2i,Pi,Q,gamma);

%% Check the original gain and Riccati equations directly, without iteration
F_Nash = zeros(6,6,2); F_free = F_Nash; checks = zeros(2,8);
for i=1:2
    a = Ai(:,:,i); b = B1i(:,:,i); d = B2i(:,:,i);
    S1 = markovAverage(P1,Pi,i); S2 = markovAverage(P2,Pi,i);
    k1 = K1(:,:,i); k2 = K2(:,:,i);
    a1 = a+b*k1;  a2 = a+d*k2;
    M1 = 1+b.'*S1*b; M2 = gamma^2*eye(3)+d.'*S2*d;
    N1 = a2.'*S1*b; N2 = a1.'*S2*d;
    err1 = P1(:,:,i)-( Q+a2.'*S1*a2-N1*(M1\N1.'));
    err2 = P2(:,:,i)-(-Q-k1.'*k1+a1.'*S2*a1-N2*(M2\N2.'));
    checks(i,:) = [min(eig(P1(:,:,i))),max(eig(P2(:,:,i))),M1,...
        min(eig((M2+M2.')/2)), norm(k1+(M1\N1.'),'fro'), norm(k2+(M2\N2.'),'fro'),...
        norm(err1,'fro'), norm(err2,'fro')];
    F_Nash(:,:,i) = a1+d*k2;
    F_free(:,:,i) = a1;
end
assert(all(checks(:,1)>0 & checks(:,2)<=0 & checks(:,3)>0 & checks(:,4)>0));
assert(max(max(checks(:,5:8)))<1e-9,'Large residual in (19) or (20).');
rho_Nash = msRadius(F_Nash,Pi); rho_free = msRadius(F_free,Pi);
assert(max(rho_Nash,rho_free)<1,'Mean-square stability test failed.');

%% Reproducible, exogenous Markov schedule shared by both runs
oldRng = rng;
rng(seed,'twister');
draws = rand(N-1,1);
rng(oldRng);
theta = zeros(N,1); theta(1) = firstMode;
for k=1:N-1
    theta(k+1) = 1 + (draws(k)>=Pi(theta(k),1));
end
nash = rollout(theta,xi0,K1,K2,F_Nash,T,A,B,G,p0,v0,dstar);
free = rollout(theta,xi0,K1,zeros(size(K2)),F_free,T,A,B,G,p0,v0,dstar);

%% Exact second moments, summed stage costs and terminal value, Eq. (22)
[rms_nash,values,costs,tail] = moments(F_Nash,Pi,xi0,N,Q,gamma,K1,K2,P1,P2);
rms_free = moments(F_free,Pi,xi0,N,Q,gamma,K1,zeros(size(K2)),P1,P2);
costGap = max(max(abs(values-costs-tail)));
assert(costGap<1e-8,'Value check failed for the Nash pair.');
fprintf('Model-based solve: %d iterations, gamma = %.3f\n',it,gamma);
for i=1:2
    fprintf('Mode %d: K1 =\n',i); disp(K1(:,:,i))
    fprintf('Mode %d: K2 =\n',i); disp(K2(:,:,i))
    fprintf('min eig(P1) = %.6f, max eig(P2) = %.6f, M1 = %.6f, min eig(M2) = %.6f\n',checks(i,1:4));
end
fprintf('Largest gain residual: %.3e, Riccati residual: %.3e\n', ...
    max(max(checks(:,5:6))),max(max(checks(:,7:8))));
fprintf('Second-moment radii: Nash %.9f, w = 0 %.9f\n',rho_Nash,rho_free);
fprintf('Expected cost plus terminal value, max discrepancy: %.3e\n',costGap);
fprintf('Both gaps inside 1 cm through t = %.1f s from t = %.1f s (Nash), %.1f s (w = 0)\n', ...
    t(end),withinBand(t,nash.X,0.01),withinBand(t,free.X,0.01));
fprintf('Nash RMS spacing norm at final time [initial mode 1, 2], m: %.6g %.6g\n',rms_nash(end,:));

R = struct('T',T,'Pi',Pi,'A',A,'B',B,'G',G,'Ai',Ai,'B1i',B1i,'B2i',B2i,...
    'Q',Q,'gamma',gamma,'seed',seed,'xi0',xi0,'dstar',dstar,'t',t,'theta',theta,...
    'P1',P1,'P2',P2,'K1',K1,'K2',K2,'F_Nash',F_Nash,'F_free',F_free,...
    'nash',nash,'free',free,'rho_Nash',rho_Nash,'rho_free',rho_free,...
    'checks',checks,'values',values,'expected_costs',costs,'tail',tail,...
    'history',history,'rms_nash',rms_nash,'rms_free',rms_free);
if makePlot, drawResults(R); end
end

function S = markovAverage(P,Pi,i)
S = Pi(i,1)*P(:,:,1)+Pi(i,2)*P(:,:,2);
end

function [Y1,Y2,K1,K2] = riccatiStep(P1,P2,Ai,B1i,B2i,Pi,Q,gamma)
Y1 = zeros(size(P1)); Y2 = zeros(size(P2));
K1 = zeros(1,6,2); K2 = zeros(3,6,2);
for i=1:2
    a = Ai(:,:,i); b = B1i(:,:,i); d = B2i(:,:,i);
    S1 = markovAverage(P1,Pi,i); S2 = markovAverage(P2,Pi,i);
    M1 = 1+b.'*S1*b; M2 = gamma^2*eye(3)+d.'*S2*d;
    % Simultaneous solution of (19) with the current pair of value kernels.
    L = [M1 b.'*S1*d; d.'*S2*b M2];
    if M1<=0 || min(eig((M2+M2.')/2))<=0 || rcond(L)<1e-13
        error('Check the weights and gamma. Invalid game update in mode %d.',i);
    end
    U = -(L\[b.'*S1*a; d.'*S2*a]);
    k1 = U(1,:); k2 = U(2:4,:);
    K1(:,:,i) = k1; K2(:,:,i) = k2;
    F = a+b*k1+d*k2; C = Q+k1.'*k1;
    Z1 = C+F.'*S1*F;
    Z2 = -C+gamma^2*(k2.'*k2)+F.'*S2*F;
    Y1(:,:,i) = (Z1+Z1.')/2;
    Y2(:,:,i) = (Z2+Z2.')/2;
end
end

function rho = msRadius(F,Pi)
% Forward recursion for vec(E[xi xi' 1{theta=i}]). Rows of Pi are current modes.
H = kron(Pi.',eye(36))*blkdiag(kron(F(:,:,1),F(:,:,1)),kron(F(:,:,2),F(:,:,2)));
rho = max(abs(eig(H)));
end

function D = rollout(theta,xi0,K1,K2,F,T,A,B,G,p0,v0,dstar)
N = numel(theta); X = zeros(N+1,6); X(1,:) = xi0.';
p = zeros(N+1,3); v = p; p(1,:) = p0.'; v(1,:) = v0.';
u = zeros(N,1); mu = zeros(N,2); w = zeros(N,3);
for k=1:N
    i = theta(k); x = X(k,:).';
    u(k) = K1(:,:,i)*x; w(k,:) = (K2(:,:,i)*x).';
    mu(k,:) = x(5:6).';  mu(k,i) = u(k);   % the unselected channel holds
    xNext = A*x(1:4)+B*mu(k,:).'+G*w(k,:).';
    X(k+1,:) = [xNext.' mu(k,:)];
    assert(norm(X(k+1,:).'-F(:,:,i)*x,inf)<1e-10);
    % Independent physical-coordinate check, including the leader disturbance.
    acc = [0 mu(k,:)]+w(k,:);
    p(k+1,:) = p(k,:)+T*v(k,:)+(T^2/2)*acc;
    v(k+1,:) = v(k,:)+T*acc;
    e = -diff(p(k+1,:)).'-dstar; r = -diff(v(k+1,:)).';
    assert(norm(X(k+1,1:4).'-reshape([e r].',4,1),inf)<1e-9);
end
D = struct('X',X,'p',p,'v',v,'u',u,'w',w,'mu',mu);
end

function [rmsGap,values,costs,tail] = moments(F,Pi,xi0,N,Q,gamma,K1,K2,P1,P2)
% Each column is one initial mode. RMS = sqrt(E[e1^2 + e2^2]).
% Only the Nash pair has the value functions given by P1,P2.
rmsGap = zeros(N+1,2); values = zeros(2); costs = zeros(2); tail = zeros(2);
for start=1:2
    Z = zeros(6,6,2); Z(:,:,start) = xi0*xi0.';
    values(start,:) = [xi0.'*P1(:,:,start)*xi0 xi0.'*P2(:,:,start)*xi0];
    for k=1:N+1
        zsum = Z(:,:,1)+Z(:,:,2);
        rmsGap(k,start) = sqrt(max(0,zsum(1,1)+zsum(3,3)));
        if k==N+1, break; end
        next = zeros(size(Z));
        for i=1:2
            Zi = F(:,:,i)*Z(:,:,i)*F(:,:,i).';
            for j=1:2
                next(:,:,j) = next(:,:,j)+Pi(i,j)*Zi;
            end
            if nargout>1
                c1 = trace((Q+K1(:,:,i).'*K1(:,:,i))*Z(:,:,i));
                c2 = -c1+gamma^2*trace(K2(:,:,i).'*K2(:,:,i)*Z(:,:,i));
                costs(start,:) = costs(start,:)+[c1 c2];
            end
        end
        Z = next;
    end
    for i=1:2
        tail(start,:) = tail(start,:) + [trace(P1(:,:,i)*Z(:,:,i)) trace(P2(:,:,i)*Z(:,:,i))];
    end
end
end

function out = withinBand(t,X,bound)
last = find(max(abs(X(:,[1 3])),[],2)>bound,1,'last');
if isempty(last), out = 0;
elseif last==numel(t), out = NaN;
else, out = t(last+1); end
end

function drawResults(R)
t = R.t; D = R.nash; lim = min(12,t(end));
clr = [0.03 0.31 0.50; 0.80 0.31 0.08];
figure('Color','w','Name','AGVs | Theorem 1','Position',[80 70 1060 740]);
for i=1:2
    subplot(3,2,i); hold on;
    plot(t,D.X(:,i),'Color',clr(1,:),'LineWidth',1.65);
    plot(t,D.X(:,i+2),'--','Color',clr(2,:),'LineWidth',1.65);
    xlim([0 lim]); grid on; box on; xlabel('Time (s)');
    if i==1, title('Nash feedback | Spacing errors'); ylabel('Error (m)'); legend('e_1','e_2');
    else, title('Nash feedback | Relative velocities'); ylabel('Speed (m/s)'); legend('r_1','r_2'); end
end
subplot(3,2,3); hold on;
stairs(t,[D.mu(:,1);D.mu(end,1)],'Color',clr(1,:),'LineWidth',1.6);
stairs(t,[D.mu(:,2);D.mu(end,2)],'--','Color',clr(2,:),'LineWidth',1.6);
title('Applied commands'); xlabel('Time (s)'); ylabel('Acceleration (m/s^2)');
legend('\mu_1','\mu_2'); xlim([0 lim]); grid on; box on;
subplot(3,2,4);
stairs(t,[R.theta;R.theta(end)],'k','LineWidth',1.25);
title('Actuator selection'); ylabel('Mode'); xlabel('Time (s)'); grid on
set(gca,'YTick',[1 2]); ylim([0.75 2.25]); xlim([0 lim]);
subplot(3,2,5);
plot(t(1:end-1),D.w,'LineWidth',1.4);
title('Equilibrium disturbance'); ylabel('Acceleration (m/s^2)'); xlabel('Time (s)');
legend('w_0','w_1','w_2'); grid on; xlim([0 lim]);
subplot(3,2,6);
semilogy(t,R.rms_nash(:,1),'-',t,R.rms_nash(:,2),'--', ...
    t,R.rms_free(:,1),'-.',t,R.rms_free(:,2),':','LineWidth',1.5);
title('RMS spacing-error norm'); ylabel('RMS (m)'); xlabel('Time (s)');
legend('Game, mode 1','Game, mode 2','w = 0, mode 1','w = 0, mode 2','Location','southwest');
grid on; xlim([0 t(end)]);
end
