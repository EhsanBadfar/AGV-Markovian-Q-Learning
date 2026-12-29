function R = AGV_SectionC_v4(makePlot, nMC, seed, outDir)
%AGV_SECTIONC_V4  Three AGVs under Markovian actuator scheduling.
% Standalone MATLAB function. No toolboxes or external data files required.
%   R = AGV_SectionC_v4;                  % all experiments, 100 paired trials
%   R = AGV_SectionC_v4(true,200,42);     % 200 independent pairs
%   R = AGV_SectionC_v4(false,10,42);     % quick test without graphics
%   R = AGV_SectionC_v4(true,100,42,'my_results');
%
% Redraw a previous run immediately, without training or new random samples:
%   AGV_SectionC_v4(R)
%   AGV_SectionC_v4(fullfile('AGV_SectionC_v3_results','SectionC.mat'))
%   AGV_SectionC_v4('SectionC.mat','my_figures')
% The optional second argument in redraw mode is the output folder.
% Results: R.base, R.cases, R.ref, R.mc, R.config, R.outputDir.
% Each run stores actual gains, both reference errors, all kernel histories,
% batch counts, curvature margins, LS residuals and raw/scaled diagnostics.
% For compatibility R.K1, R.K2, R.err1, R.err2, R.delta are the baseline.
% Index j+1 corresponds to policy j. Batch j+1 is collected under policy j.
% xi = [e1;r1;e2;r2;mu1_previous;mu2_previous]. Signed gains u=K1*xi,
% w=K2*xi. No model-based solution enters the training or stopping rule.
%
% Experiment 3 replays the baseline policy/critic history on fresh data.
% Both arms see the same scheduling transitions and excitation samples.
% The comparison arm resets only at the start of each learning batch.
% It never updates the gains. The comparison is not a second learner.
% All figures have linear axes, white backgrounds and no grid.
% C1 uses markers at each integer j and a common horizontal legend below
% the panels. The star marks the stopping iteration, not a zero gain error.
% C2: center the legend over the data axes, not over the full figure.
% The three numerical experiments and figures C1 and C3 are unchanged from v3.
if nargin>=1 && (isstruct(makePlot) || ischar(makePlot) || isa(makePlot,'string'))
    if isstruct(makePlot)
        R=makePlot;
    else
        data=load(char(makePlot),'R'); assert(isfield(data,'R'),'A saved SectionC.mat containing R is required.');
        R=data.R;
    end
    if nargin<2 || isempty(nMC), outDir=fullfile(pwd,'AGV_SectionC_v4_figures');
    else, outDir=char(nMC); end
    assert(isfield(R,'cases') && isfield(R,'mc') && isfield(R,'base'),'Use a result from AGV_SectionC, AGV_SectionC_v2, AGV_SectionC_v3 or AGV_SectionC_v4.');
    if ~exist(outDir,'dir'), mkdir(outDir); end
    R.outputDir=outDir;
    compactSummary(R); makeFigures(R);
    fprintf('Figures and table saved in %s\n',outDir);
    return
end
if nargin<1 || isempty(makePlot), makePlot=true; end
if nargin<2 || isempty(nMC), nMC=100; end
if nargin<3 || isempty(seed), seed=42; end
if nargin<4 || isempty(outDir), outDir=fullfile(pwd,'AGV_SectionC_v4_results'); end
assert(isscalar(makePlot) && any(makePlot==[false true]),'Invalid plot flag.');
assert(isscalar(nMC) && isfinite(nMC) && nMC>=2 && nMC==fix(nMC),'nMC must be an integer >= 2.');
assert(isscalar(seed) && isfinite(seed) && seed>=0 && seed==fix(seed) && seed<2^32,'Invalid seed.');
old=rng; restore=onCleanup(@() rng(old)); %#ok<NASGU>
if ~exist(outDir,'dir'), mkdir(outDir); end
c=struct(); c.T=0.1; T=c.T; g=[T^2/2;T];
A=kron(eye(2),[1 T;0 1]);
B=kron([-1 0;1 -1],g);
G=kron([1 -1 0;0 1 -1],g);
c.Pi=[0.8 0.2;0.2 0.8];
c.Q=diag([4 1 4 1 0.1 0.1]);
c.gamma=13; c.beta=60; c.seed=seed;
c.reset=[0.5;0;-0.3;0;0;0]; c.firstMode=1;
c.L=120; c.Ts=24; c.sigma1=0.4; c.Sigma2=0.09*eye(3);
c.tol=1e-4; c.consecutive=2; c.maxIter=1600;
c.verbose=false; c.R=400; c.compareTol=1e-2;
c.mcSeed=mod(seed+100003,2^32); c.nMC=nMC;
c.engine=version;
if exist('OCTAVE_VERSION','builtin'), c.engine=['GNU Octave ' version]; end
% Columns: beta, a, b. Initial u_i=a*e_i+b*r_i, K2=0.
% One change at a time around the baseline. Identical random streams.
design=[c.beta 0 0;1 0 0;30 0 0;c.beta -0.4 -0.8;c.beta 0.4 0.8];
names={'Baseline','Beta 1','Beta 30','Unstable','Stable'};
plant=@(xi,i,u,w) sampleAGV(xi,i,u,w,A,B,G);
fprintf('\nAGV | Section C | gamma=%g, L=%d, Ts=%d, seed=%d\n',c.gamma,c.L,c.Ts,seed);
for k=1:size(design,1)
    rng(seed,'twister');
    ck=c; ck.beta=design(k,1); ck.a=design(k,2); ck.b=design(k,3);
    fprintf('Training %d/%d: beta=%g, a=%g, b=%g\n',k,size(design,1),ck.beta,ck.a,ck.b);
    S=train(plant,ck); S.config=ck; S.name=names{k};
    if k==1, runs=S; else, runs(k)=S; end
end
% Model-based reference and all model-based diagnostics are offline.
ref=theorem1(A,B,G,c);
for k=1:numel(runs)
    S=runs(k); S.ref=ref; S=validateGains(S);
    S=offlineChecks(S);
    if k==1, cases=S; else, cases(k)=S; end
end
R=struct(); R.config=c; R.ref=ref; R.base=cases(1); R.cases=cases;
R.design=design; R.outputDir=outDir;
R.K1=R.base.K1; R.K2=R.base.K2; R.err1=R.base.err1; R.err2=R.base.err2;
R.delta=R.base.delta; R.iter=R.base.iter; R.nUpdates=R.base.nUpdates;
R.rankPhi=R.base.rankPhi; R.condPhi=R.base.condPhi; R.condScaled=R.base.condScaled;
R.totalTransitions=R.base.totalTransitions; R.retained=R.base.retained;
R.P1=R.base.P1; R.P2=R.base.P2; R.H=R.base.H; R.bound=R.base.bound;
R.rhoFree=R.base.rhoFree; R.rhoPair=R.base.rhoPair;
R.maxErr1=R.base.maxErr1; R.maxErr2=R.base.maxErr2;
R.maxError=R.base.maxError; R.stableFree=R.base.stableFree;
R.stablePair=R.base.stablePair; R.H0=R.base.H0; R.histH=R.base.histH;
R.ref.H=R.base.ref.H;
R.histK1=R.base.histK1; R.histK2=R.base.histK2; R.steps=R.base.steps;
showLearning(R);
rng(c.mcSeed,'twister');
fprintf('\nExperiment 3: %d paired trials, %d batches per trial.\n',nMC,R.nUpdates);
R.mc=pairedStudy(R.base,A,B,G,c);
showData(R);
save(fullfile(outDir,'SectionC.mat'),'R','-v7');
exportData(R);
compactSummary(R);
if makePlot, makeFigures(R); end
fprintf('\nOutput folder: %s\n',outDir);
end

function xn = sampleAGV(xi,i,u,w,A,B,G)
mu = xi(5:6); mu(i) = u;       % update just one actuator, hold the other
xn = [A*xi(1:4)+B*mu+G*w; mu];
end

function R = train(plant,c)
% Two critics per mode. H(:,:,p,i) corresponds to player p and mode i.
% H0 is held fixed across the three beta=60 cases. P0 follows (43).
H = zeros(10,10,2,2);
for i=1:2
    H(:,:,1,i) = blkdiag(c.beta*c.Q,1,zeros(3));
    H(:,:,2,i) = blkdiag(-c.beta*c.Q,-1,c.gamma^2*eye(3));
end
K1 = zeros(1,6,2); K2 = zeros(3,6,2);
K1(1,1:2,1)=[c.a c.b]; K1(1,3:4,2)=[c.a c.b];
R.H0 = H; R.K10=K1; R.K20=K2;
N = c.maxIter;
hist1 = zeros(1,6,2,N+1); hist2 = zeros(3,6,2,N+1);
histH=zeros(10,10,2,2,N+1); histH(:,:,:,:,1)=H;
rkRaw=zeros(N,2); condRaw=rkRaw; sigmaMin=rkRaw; rawZ4=rkRaw;
rawPhi2=rkRaw; rawPsi2=zeros(N,2,2); modeEnd=zeros(N,1);
hist1(:,:,:,1) = K1; hist2(:,:,:,1) = K2;
delta = zeros(N,1); steps = zeros(N,1); rk = zeros(N,2);
kappa = zeros(N,2); margin1 = zeros(N,2); margin2 = zeros(N,2);
lsRes = zeros(N,2);
% The lower triangle in column order yields z1^2,z1*z2,...,z2^2,...,z10^2.
mask = tril(true(10)); [a,b] = find(mask);
theta = c.firstMode; streak = 0;
for j=1:N
    [Z,Xn,theta,steps(j)] = collect(plant,c,K1,K2,theta);
    Hnew = zeros(size(H)); modeEnd(j)=theta;
    for i=1:2
        z = Z(:,:,i); xn = Xn(:,:,i);
        Phi = z(:,a).*z(:,b);                         % (30), (37)
        q = sum((z(:,1:6)*c.Q).*z(:,1:6),2)+z(:,7).^2;
        Y = [q, -q + c.gamma^2*sum(z(:,8:10).^2,2)]; % (14)-(15)
        % (34)-(36): same observed successor, both possible NEXT modes.
        % Use the old policies without exploration, and only the old critics.
        for s=1:2
            V = [xn, xn*K1(:,:,s).', xn*K2(:,:,s).'];
            for p=1:2
                Y(:,p) = Y(:,p)+c.Pi(i,s)*sum((V*H(:,:,p,s)).*V,2);
            end
        end
        % Theorem 3 uses the raw regression data. Scaling is only for QR.
        [rkRaw(j,i),condRaw(j,i),sigmaMin(j,i)]=svStats(Phi);
        rawZ4(j,i)=mean(sum(z.^2,2).^2);
        rawPhi2(j,i)=sum(Phi(:).^2);
        rawPsi2(j,i,:)=reshape(sum(Y.^2,1),1,1,2);
        % Full-rank unregularized LS (39) with column scaling and QR.
        scale = sqrt(sum(Phi.^2,1));
        if any(~isfinite(scale)) || any(scale<=0)
            error('Invalid feature column at step %d, mode %d.',j,i);
        end
        D = bsxfun(@rdivide,Phi,scale);
        sv = svd(D,0);
        rk(j,i) = sum(sv>max(size(D))*eps(sv(1)));
        kappa(j,i) = sv(1)/sv(end);
        if rkRaw(j,i)~=55 || rk(j,i)~=55 || kappa(j,i)>1e8
            error('Check excitation and rollout length. Step %d, mode %d, rank %d, cond %.2e.',...
                j,i,rk(j,i),kappa(j,i));
        end
        coeff = bsxfun(@rdivide,D\Y,scale.');
        lsRes(j,i) = norm(Phi*coeff-Y,'fro')/max(1,norm(Y,'fro'));
        if ~isfinite(lsRes(j,i)) || lsRes(j,i)>1e-9
            error('Excessive regression residual at step %d, mode %d.',j,i);
        end
        for p=1:2
            W = zeros(10); W(mask) = coeff(:,p);
            Hnew(:,:,p,i) = (W+W.')/2; % off-diagonal coefficients halved, (31)
        end
    end

    % (40a)-(40b): all modes evaluated synchronously, then w before u.
    U = zeros(size(K1)); Wgain = zeros(size(K2));
    for i=1:2
        H1 = Hnew(:,:,1,i); H2 = Hnew(:,:,2,i);
        M1 = H1(7,7); M2 = H2(8:10,8:10);
        margin1(j,i) = M1; margin2(j,i) = min(eig(M2));
        if M1<=0 || margin2(j,i)<=0
            error('Nonpositive action curvature at step %d, mode %d.',j,i);
        end
        Wgain(:,:,i) = -(M2\(H2(8:10,1:6)+H2(8:10,7)*K1(:,:,i)));
        U(:,:,i) = -(H1(7,1:6)+H1(7,8:10)*Wgain(:,:,i))/M1;
        delta(j) = max([delta(j),norm(U(:,:,i)-K1(:,:,i),'fro'),...
                        norm(Wgain(:,:,i)-K2(:,:,i),'fro')]);
    end
    K1 = U; K2 = Wgain; H = Hnew;
    histH(:,:,:,:,j+1)=H;
    hist1(:,:,:,j+1) = K1; hist2(:,:,:,j+1) = K2;
    if delta(j)<c.tol, streak = streak+1; else, streak = 0; end
    if c.verbose && (j==1 || mod(j,100)==0 || streak>=c.consecutive)
        fprintf('j = %4d   max gain change = %.3e   transitions this update = %d\n',j,delta(j),steps(j));
    end
    if streak>=c.consecutive, break; end
end
if streak<c.consecutive, error('Gain tolerance not reached after %d updates.',N); end
R.K1 = K1; R.K2 = K2; R.H = H; R.iter = (0:j).';
R.nUpdates = j;
R.totalTransitions = sum(steps(1:j)); R.retained = 2*c.L*j;
R.P1 = zeros(6,6,2); R.P2 = R.P1;
for i=1:2
    policy = [eye(6);K1(:,:,i);K2(:,:,i)];
    R.P1(:,:,i) = policy.'*H(:,:,1,i)*policy;
    R.P2(:,:,i) = policy.'*H(:,:,2,i)*policy;
end
R.histK1 = hist1(:,:,:,1:j+1); R.histK2 = hist2(:,:,:,1:j+1);
R.delta = delta(1:j); R.steps = steps(1:j);
R.histH=histH(:,:,:,:,1:j+1);
R.rankPhi=rkRaw(1:j,:); R.condPhi=condRaw(1:j,:); R.sigmaMin=sigmaMin(1:j,:);
R.rankScaled=rk(1:j,:); R.modeEnd=modeEnd(1:j);
R.batchMeanZ4=rawZ4(1:j,:); R.batchPhi2=rawPhi2(1:j,:); R.batchPsi2=rawPsi2(1:j,:,:);
R.rollouts=ceil(R.steps/c.Ts);
R.condScaled = kappa(1:j,:);
R.minHuu = margin1(1:j,:); R.minEigHww = margin2(1:j,:);
R.lsResidual = lsRes(1:j,:);
end

function [Z,Xn,theta,k] = collect(plant,c,K1,K2,theta)
% Save the first L transitions for each mode. The plant and schedule still
% advance when the current mode's buffer is full. Only xi is reset.
Z = zeros(c.L,10,2); Xn = zeros(c.L,6,2);
cnt = [0 0]; k = 0; C = chol(c.Sigma2,'lower');
while any(cnt<c.L)
    xi = c.reset;
    noise = randn(4,c.Ts); draws = rand(1,c.Ts);
    for h=1:c.Ts
        i = theta;
        u = K1(:,:,i)*xi + c.sigma1*noise(1,h);
        w = K2(:,:,i)*xi + C*noise(2:4,h);
        next = plant(xi,i,u,w);
        if cnt(i)<c.L
            cnt(i) = cnt(i)+1;
            Z(cnt(i),:,i) = [xi;u;w].';
            Xn(cnt(i),:,i) = next.'; % before any reset
        end
        k = k+1; xi = next;
        theta = 1+(draws(h)>=c.Pi(i,1));
        if all(cnt==c.L), break; end
    end
end
end

function ref = theorem1(A,B,G,c)
% Independent model-based reference. Solve the coupled stationarity system
% simultaneously, then use (20a,b). No training data enter this calculation.
I = eye(2); Ai = zeros(6,6,2); Bi = zeros(6,1,2);
D = [G;zeros(2,3)];
for i=1:2
    e = I(:,i); holdMap = I-e*e.';
    Ai(:,:,i) = [A B*holdMap; zeros(2,4) holdMap];
    Bi(:,:,i) = [B*e;e];
end
P1 = zeros(6,6,2); P2 = P1; Y1 = P1; Y2 = P2;
K1 = zeros(1,6,2); K2 = zeros(3,6,2);
for j=1:5000
    for i=1:2
        a = Ai(:,:,i); b = Bi(:,:,i);
        S = c.Pi(i,1)*P1(:,:,1)+c.Pi(i,2)*P1(:,:,2);
        W = c.Pi(i,1)*P2(:,:,1)+c.Pi(i,2)*P2(:,:,2);
        M1 = 1+b.'*S*b; M2 = c.gamma^2*eye(3)+D.'*W*D;
        J = [M1 b.'*S*D; D.'*W*b M2];
        if M1<=0 || min(eig((M2+M2.')/2))<=0 || rcond(J)<1e-13
            error('Invalid reference equations at step %d, mode %d.',j,i);
        end
        gains = -(J\[b.'*S*a; D.'*W*a]);
        u = gains(1,:); w = gains(2:4,:);
        K1(:,:,i) = u; K2(:,:,i) = w;
        a1 = a+b*u; a2 = a+D*w;
        N1 = a2.'*S*b; N2 = a1.'*W*D;
        y1 = c.Q+a2.'*S*a2-N1*(M1\N1.');
        y2 = -c.Q-u.'*u+a1.'*W*a1-N2*(M2\N2.');
        Y1(:,:,i) = (y1+y1.')/2; Y2(:,:,i) = (y2+y2.')/2;
    end
    residual = max(norm(Y1(:)-P1(:)),norm(Y2(:)-P2(:)));
    if residual<3e-12, break; end
    P1 = Y1; P2 = Y2;
end
assert(residual<3e-12,'The reference Riccati solver did not converge.');
for i=1:2
    assert(min(eig(P1(:,:,i)))>0 && max(eig(P2(:,:,i)))<=0,...
        'Theorem 1 value-kernel sign test failed.');
end
ref = struct('K1',K1,'K2',K2,'P1',P1,'P2',P2,'residual',residual,...
             'Ai',Ai,'B1i',Bi,'B2',D);
% Explicit residuals at the returned reference, using the original equations.
ref.gainResidual = zeros(2,2); ref.riccatiResidual = zeros(2,2);
ref.minM = zeros(2,2);
for i=1:2
    a = Ai(:,:,i); b = Bi(:,:,i); u = K1(:,:,i); w = K2(:,:,i);
    S = c.Pi(i,1)*P1(:,:,1)+c.Pi(i,2)*P1(:,:,2);
    W = c.Pi(i,1)*P2(:,:,1)+c.Pi(i,2)*P2(:,:,2);
    M1 = 1+b.'*S*b; M2 = c.gamma^2*eye(3)+D.'*W*D;
    N1 = (a+D*w).'*S*b; N2 = (a+b*u).'*W*D;
    ref.minM(i,:) = [M1,min(eig((M2+M2.')/2))];
    ref.gainResidual(i,:) = [norm(u+N1.'/M1,'fro'),norm(w+(M2\N2.'),'fro')];
    ref.riccatiResidual(i,:) = [norm(P1(:,:,i)-Y1(:,:,i),'fro'),norm(P2(:,:,i)-Y2(:,:,i),'fro')];
end
assert(min(ref.minM(:))>0 && max(ref.gainResidual(:))<1e-9 && ...
       max(ref.riccatiResidual(:))<1e-9,'Reference check failed for (19)-(20).');
end

function R = validateGains(R)
% Errors are diagnostics only. None is used to train or to stop.
r = R.ref; n = numel(R.iter);
R.err1 = zeros(n,2); R.err2 = zeros(n,2);
F = zeros(6,6,2); F0 = F;
for i=1:2
    for j=1:n
        R.err1(j,i) = norm(R.histK1(:,:,i,j)-r.K1(:,:,i),'fro');
        R.err2(j,i) = norm(R.histK2(:,:,i,j)-r.K2(:,:,i),'fro');
    end
    F0(:,:,i) = r.Ai(:,:,i)+r.B1i(:,:,i)*R.K1(:,:,i);
    F(:,:,i) = F0(:,:,i)+r.B2*R.K2(:,:,i);
end
R.rhoPair = msRadius(F,R.config.Pi);
R.rhoNash = R.rhoPair; % compatibility with the earlier output field
R.rhoFree = msRadius(F0,R.config.Pi);
R.maxError = max([R.err1(end,:),R.err2(end,:)]);
R.maxErr1 = max(R.err1(end,:)); R.maxErr2 = max(R.err2(end,:));
R.stablePair = R.rhoPair<1;
R.stableFree = R.rhoFree<1;
R.bound = energyCheck(F0,r.B2,R.K1,R.config,R.config.gamma);
end

function printGains(K)
% Values are printed to eight decimals. Full precision is retained in R.
fprintf(' %12.8f %12.8f %12.8f %12.8f %12.8f %12.8f\n',K.');
end

function rho = msRadius(F,Pi)
W = blkdiag(kron(F(:,:,1),F(:,:,1)),kron(F(:,:,2),F(:,:,2)));
rho = max(abs(eig(kron(Pi.',eye(36))*W)));
end

function out=energyCheck(F,D,K,c,level)
% Offline sufficient test at the actual finite-iteration control gains.
% Seek X_i positive definite with
% [F_i D]' E_i(X) [F_i D] + diag(Q+K_i'K_i-X_i, -level^2 I) < 0.
% A small positive offset is used to find X. The original inequality is
% checked directly. Failure is inconclusive, and never feeds back into training.
X=zeros(6,6,2); Y=X; eye3=eye(3);
out=struct('level',level,'verified',false,'X',[],'minEigX',NaN,'maxEigLMI',NaN);
for j=1:5000
    for i=1:2
        S=c.Pi(i,1)*X(:,:,1)+c.Pi(i,2)*X(:,:,2);
        M=level^2*eye3-D.'*S*D;
        if any(~isfinite(M(:))) || min(eig((M+M.')/2))<=1e-8, return; end
        a=F(:,:,i); u=K(:,:,i); v=D.'*S*a;
        y=c.Q+u.'*u+1e-4*eye(6)+a.'*S*a+v.'*(M\v);
        Y(:,:,i)=(y+y.')/2;
    end
    if any(~isfinite(Y(:))), return; end
    if norm(Y(:)-X(:))<1e-9, break; end
    X=Y;
end
out.X=X; out.minEigX=Inf; out.maxEigLMI=-Inf;
for i=1:2
    S=c.Pi(i,1)*X(:,:,1)+c.Pi(i,2)*X(:,:,2);
    a=[F(:,:,i),D]; u=K(:,:,i);
    Z=a.'*S*a+blkdiag(c.Q+u.'*u-X(:,:,i),-level^2*eye3);
    out.minEigX=min(out.minEigX,min(eig(X(:,:,i))));
    out.maxEigLMI=max(out.maxEigLMI,max(eig((Z+Z.')/2)));
end
out.verified=out.minEigX>1e-8 && out.maxEigLMI < -1e-8;
end

function [rk,cn,sm]=svStats(Phi)
s=svd(Phi,0); sm=s(end);
rk=sum(s>max(size(Phi))*eps(s(1)));
if sm==0, cn=Inf; else, cn=s(1)/sm; end
end

function S=offlineChecks(S)
% X=(P1,P2,K1) is tested using max block Frobenius norm (49)-(50).
% For each mode, obtain the initial P from (43), including the gain term.
c=S.config; r=S.ref; n=S.nUpdates; I=eye(6); D=r.B2;
S.normX0=0; S.minP10=Inf; S.P10=zeros(6,6,2); S.P20=S.P10;
S.rhoHistory=zeros(n+1,2); S.errP=zeros(n+1,2,2);
S.errH=zeros(n+1,2,2); S.lemma1=zeros(n,2,3);
S.ref.H=zeros(10,10,2,2); S.minEigP1=zeros(n+1,2); S.maxEigP2=zeros(n+1,2);
for i=1:2
    J=[r.Ai(:,:,i) r.B1i(:,:,i) D];
    for p=1:2
        if p==1, P=r.P1; omega=blkdiag(c.Q,1,zeros(3));
        else, P=r.P2; omega=blkdiag(-c.Q,-1,c.gamma^2*eye(3)); end
        S.ref.H(:,:,p,i)=omega+J.'*(c.Pi(i,1)*P(:,:,1)+c.Pi(i,2)*P(:,:,2))*J;
    end
end
for j=1:n+1
    F0=zeros(6,6,2); F=F0; P1=F0; P2=F0;
    for i=1:2
        u=S.histK1(:,:,i,j); w=S.histK2(:,:,i,j); K=[I;u;w];
        H=S.histH(:,:,:,:,j);
        P1(:,:,i)=K.'*H(:,:,1,i)*K; P2(:,:,i)=K.'*H(:,:,2,i)*K;
        S.minEigP1(j,i)=min(eig(P1(:,:,i))); S.maxEigP2(j,i)=max(eig(P2(:,:,i)));
        S.errP(j,i,1)=norm(P1(:,:,i)-r.P1(:,:,i),'fro');
        S.errP(j,i,2)=norm(P2(:,:,i)-r.P2(:,:,i),'fro');
        for p=1:2
            S.errH(j,i,p)=norm(H(:,:,p,i)-S.ref.H(:,:,p,i),'fro');
        end
        F0(:,:,i)=r.Ai(:,:,i)+r.B1i(:,:,i)*u;
        F(:,:,i)=F0(:,:,i)+D*w;
        if j==1
            S.normX0=max([S.normX0,norm(P1(:,:,i),'fro'),norm(P2(:,:,i),'fro'),norm(u,'fro')]);
            S.minP10=min(S.minP10,S.minEigP1(j,i));
        end
    end
    S.rhoHistory(j,:)=[msRadius(F0,c.Pi),msRadius(F,c.Pi)];
    if j==1, S.P10=P1; S.P20=P2; end
    if j<=n
        % Independent model-based evaluation of Lemma 1, (45)-(46).
        for i=1:2
            a=r.Ai(:,:,i); b=r.B1i(:,:,i);
            E1=c.Pi(i,1)*P1(:,:,1)+c.Pi(i,2)*P1(:,:,2);
            E2=c.Pi(i,1)*P2(:,:,1)+c.Pi(i,2)*P2(:,:,2);
            w=-( (c.gamma^2*eye(3)+D.'*E2*D)\(D.'*E2*F0(:,:,i)) );
            u=-(b.'*E1*(a+D*w))/(1+b.'*E1*b);
            J=[a b D]; H1=blkdiag(c.Q,1,zeros(3))+J.'*E1*J;
            H2=blkdiag(-c.Q,-1,c.gamma^2*eye(3))+J.'*E2*J;
            S.lemma1(j,i,1)=norm(u-S.histK1(:,:,i,j+1),'fro');
            S.lemma1(j,i,2)=norm(w-S.histK2(:,:,i,j+1),'fro');
            S.lemma1(j,i,3)=max(norm(H1-S.histH(:,:,1,i,j+1),'fro'),...
                                norm(H2-S.histH(:,:,2,i,j+1),'fro'));
        end
    end
end
S.rhoInitial=S.rhoHistory(1,1);
% Zero control preserves a nonzero constant spacing error. Its exact
% radius is one. A defective unit eigenvalue is sensitive to roundoff.
if ~any(S.K10(:))
    S.rhoInitial=1; S.rhoHistory(1,:)=1; S.initialClass='Nonstabilizing';
elseif S.rhoInitial>1+1e-7
    S.initialClass='Unstable';
elseif S.rhoInitial<1-1e-7
    S.initialClass='Stable';
else
    S.initialClass='Near boundary';
end
S.inCR=S.normX0<=c.R && S.minP10>=0;
S.maxErrorHistory=max([S.err1 S.err2],[],2);
k=find(S.maxErrorHistory < c.compareTol,1,'first');
S.firstHit=NaN; S.firstHitSteps=NaN; S.lastEntry=NaN;
if ~isempty(k)
    S.firstHit=k-1; S.firstHitSteps=sum(S.steps(1:k-1));
    S.lastEntry=find(S.maxErrorHistory>=c.compareTol,1,'last');
    if isempty(S.lastEntry), S.lastEntry=0; end
    if S.maxErrorHistory(end)>=c.compareTol, S.lastEntry=NaN; end
end
S.firstStable=NaN;
k=find(S.rhoHistory(:,1)<1-1e-7,1,'first');
if ~isempty(k), S.firstStable=k-1; end
assert(S.inCR,'An initialization lies outside the selected C_R.');
assert(all(S.delta(end-c.consecutive+1:end)<c.tol),'Stopping check failed.');
assert(all(S.rankPhi(:)==55),'Raw Phi is rank deficient.');
end

function showLearning(R)
c=R.config; r=R.ref;
fprintf('\nExperiment 1 | Theorem 1 reference vs. learned gains\n');
fprintf('Residuals: gain %.3e, Riccati %.3e\n',max(r.gainResidual(:)),max(r.riccatiResidual(:)));
for i=1:2
    fprintf('\nMode %d | Reference K1 then K2\n',i);
    printGains([r.K1(:,:,i);r.K2(:,:,i)]);
    fprintf('Learned K1 then K2\n'); printGains([R.K1(:,:,i);R.K2(:,:,i)]);
    fprintf('Final errors: K1 %.7e, K2 %.7e\n',R.err1(end,i),R.err2(end,i));
end
fprintf('Updates %d | generated %d | retained %d | last gain change %.7g\n',...
    R.nUpdates,R.totalTransitions,R.retained,R.delta(end));
fprintf('Stopped MS radii: w=0 %.8f, pair %.8f. Storage test passed: %d\n',...
    R.rhoFree,R.rhoPair,R.bound.verified);
fprintf('Experiment 2 | R=%g, max block Frobenius norm, all cases in C_R\n',c.R);
fprintf(' beta      a      b       ||X0||  minEigP10   rho0  firstHit    stop       errK1       errK2\n');
for k=1:numel(R.cases)
    S=R.cases(k);
    fprintf('%5g %6.2f %6.2f %11.4f %9.3g %7.4f %8g %7d %11.4g %11.4g\n',...
        S.config.beta,S.config.a,S.config.b,S.normX0,S.minP10,S.rhoInitial,...
        S.firstHit,S.nUpdates,S.maxErr1,S.maxErr2);
end
fprintf('First hit is a post-training diagnostic, max gain error < %.2g.\n',c.compareTol);
fprintf('Lemma 1, largest one-step discrepancy in K1, K2 and H: %.3e, %.3e, %.3e\n',...
    max(max(R.base.lemma1(:,:,1))),max(max(R.base.lemma1(:,:,2))),max(max(R.base.lemma1(:,:,3))));
end

function M=pairedStudy(S,A,B,G,c)
% All trials start in mode 1 only once. Each trial's Markov chain carries
% over to the next batch, even when the augmented state is reset.
% Columns of X are trajectories. The arms share the same random inputs.
n=S.nUpdates; m=c.nMC; L=c.L; N=L*m;
M.j=(0:n-1).'; M.nTrials=m; M.seed=c.mcSeed;
M.scheme={'Periodic reset','Batch start only'};
M.steps=zeros(n,m); M.startMode=M.steps; M.endMode=M.steps;
M.z4=zeros(n,L,2,2); M.z4SE=M.z4;
M.phi2=zeros(n,2,2); M.psi2=zeros(n,2,2,2);
M.phi2SE=M.phi2; M.psi2SE=M.psi2;
M.rankPhi=zeros(n,m,2,2); M.condPhi=M.rankPhi; M.sigmaMin=M.rankPhi;
M.batchMaxZ=zeros(n,m,2,2); M.batchPhi2=M.batchMaxZ;
M.batchPsi2=zeros(n,m,2,2,2); M.batchMeanZ4=M.batchMaxZ;
M.maxZ4=zeros(n,2); M.maxPhi2=zeros(n,2); M.maxPsi2=zeros(n,2,2);
M.maxZ4Slot=zeros(n,2); M.maxZ4Mode=zeros(n,2);
M.maxZ4SE=zeros(n,2); M.minRank=zeros(n,2); M.maxCond=zeros(n,2);
M.rankFailures=zeros(n,2); M.medianCond=zeros(n,2);
M.minSigma=zeros(n,2);

theta=c.firstMode*ones(1,m); C=chol(c.Sigma2,'lower');
[a,b]=find(tril(true(10)));
for j=1:n
    M.startMode(j,:)=theta;
    H=S.histH(:,:,:,:,j); U=S.histK1(:,:,:,j); W=S.histK2(:,:,:,j);
    [Z,Xn,theta,steps]=collectPairs(A,B,G,c,U,W,theta,C);
    M.steps(j,:)=steps; M.endMode(j,:)=theta;
    assert(all(steps>=2*L),'Too few transitions in the paired experiment.');

    for i=1:2
        for arm=1:2
            z=Z(:,:,i,arm); xn=Xn(:,:,i,arm);
            % For (57), average over independent trials at fixed (j,i,l)
            % before maximizing over the mode and retained sample number.
            z4=reshape(sum(z.^2,1).^2,L,m);
            M.z4(j,:,i,arm)=mean(z4,2).';
            M.z4SE(j,:,i,arm)=std(z4,0,2).'/sqrt(m);
            M.batchMaxZ(j,:,i,arm)=max(z4,[],1).^(1/4);
            M.batchMeanZ4(j,:,i,arm)=mean(z4,1);
            % Raw features and both raw Bellman targets as in (34)-(38).
            Phi=z(a,:).*z(b,:);
            q=sum((c.Q*z(1:6,:)).*z(1:6,:),1)+z(7,:).^2;
            Y=[q;-q+c.gamma^2*sum(z(8:10,:).^2,1)];
            for s=1:2
                V=[xn;U(:,:,s)*xn;W(:,:,s)*xn];
                for p=1:2
                    Y(p,:)=Y(p,:)+c.Pi(i,s)*sum((H(:,:,p,s)*V).*V,1);
                end
            end
            ph=reshape(sum(Phi.^2,1),L,m); ph=sum(ph,1);
            M.batchPhi2(j,:,i,arm)=ph; M.phi2(j,i,arm)=mean(ph);
            M.phi2SE(j,i,arm)=std(ph)/sqrt(m);
            for p=1:2
                ps=sum(reshape(Y(p,:).^2,L,m),1);
                M.batchPsi2(j,:,i,p,arm)=ps; M.psi2(j,i,p,arm)=mean(ps);
                M.psi2SE(j,i,p,arm)=std(ps)/sqrt(m);
            end
            % A separate SVD for each unscaled L-by-55 regression matrix.
            for t=1:m
                idx=(t-1)*L+(1:L);
                [rk,cn,sm]=svStats(Phi(:,idx).');
                M.rankPhi(j,t,i,arm)=rk; M.condPhi(j,t,i,arm)=cn;
                M.sigmaMin(j,t,i,arm)=sm;
            end
            % A sample-by-sample check of the raw feature identity.
            if j==1
                assert(max(abs(sum(Phi.^2,1)-0.5*(z4(:).'+sum(z.^4,1)))...
                    ./max(1,sum(Phi.^2,1)))<1e-12,'Feature ordering error.');
            end
        end
    end
    for arm=1:2
        z4=reshape(M.z4(j,:,:,arm),L,2); [v,id]=max(z4(:));
        [ell,i]=ind2sub([L 2],id); M.maxZ4(j,arm)=v;
        M.maxZ4Slot(j,arm)=ell; M.maxZ4Mode(j,arm)=i;
        M.maxZ4SE(j,arm)=M.z4SE(j,ell,i,arm);
        M.maxPhi2(j,arm)=max(M.phi2(j,:,arm));
        M.maxPsi2(j,:,arm)=reshape(max(M.psi2(j,:,:,arm),[],2),1,2);
        rk=M.rankPhi(j,:,:,arm); cn=M.condPhi(j,:,:,arm); sm=M.sigmaMin(j,:,:,arm);
        M.minRank(j,arm)=min(rk(:)); M.rankFailures(j,arm)=sum(rk(:)<55);
        M.maxCond(j,arm)=max(cn(:)); M.medianCond(j,arm)=median(cn(:));
        M.minSigma(j,arm)=min(sm(:));
    end
    if mod(j,25)==0 || j==n, fprintf('  Paired batches %d/%d\n',j,n); end
end

assert(all(isfinite(M.z4(:))) && all(isfinite(M.phi2(:))) && all(isfinite(M.psi2(:))),...
    'The measured moments exceeded the numeric range.');
assert(isequal(M.startMode(2:end,:),M.endMode(1:end-1,:)),'Scheduling chain was interrupted.');
M.maxByArm=[max(M.maxZ4,[],1);max(M.maxPhi2,[],1);...
    reshape(max(M.maxPsi2,[],1),2,2)];
M.peakJ=zeros(4,2);
for arm=1:2
    [~,k]=max([M.maxZ4(:,arm),M.maxPhi2(:,arm),M.maxPsi2(:,:,arm)],[],1);
    M.peakJ(:,arm)=k(:)-1;
end
M.ratio=M.maxByArm(:,2)./M.maxByArm(:,1);
M.totalPerArm=sum(M.steps(:)); M.retainedPerArm=n*2*L*m;
M.maxAtJ0=[M.maxZ4(1,:);M.maxPhi2(1,:);reshape(M.maxPsi2(1,:,:),2,2)];
M.beta=c.beta; M.Ts=c.Ts;
% Paired descriptive statistics supplement the high-order moment estimates.
% These per-trial maxima do not enter the estimators in (57)-(58).
M.trialMaxZ=reshape(max(M.batchMaxZ,[],3),n,m,2);
M.medianMaxZ=reshape(median(M.trialMaxZ,2),n,2);
M.medianPairedRatio=median(M.trialMaxZ(:,:,2)./M.trialMaxZ(:,:,1),2);
M.pairedFraction=mean(M.trialMaxZ(:,:,2)>M.trialMaxZ(:,:,1),2);
M.firstBatchMedian=M.medianMaxZ(1,:);
M.peakSE=zeros(4,2);
for arm=1:2
    for p=1:4
        j=M.peakJ(p,arm)+1;
        if p==1
            M.peakSE(p,arm)=M.maxZ4SE(j,arm);
        elseif p==2
            [~,i]=max(M.phi2(j,:,arm)); M.peakSE(p,arm)=M.phi2SE(j,i,arm);
        else
            [~,i]=max(M.psi2(j,:,p-2,arm)); M.peakSE(p,arm)=M.psi2SE(j,i,p-2,arm);
        end
    end
end
end

function [Z,Xn,theta,steps]=collectPairs(A,B,G,c,U,W,theta,C)
% Vectorized simulator for fresh, independent trials with matched arms.
% The first L samples of each mode are retained without any filtering.
L=c.L; m=numel(theta); N=L*m;
Z=zeros(10,N,2,2); Xn=zeros(6,N,2,2);
cnt=zeros(2,m); steps=zeros(1,m); active=true(1,m);
x=repmat(c.reset,1,2*m); h=0;
while any(active)
    if mod(h,c.Ts)==0
        q=find(active); x(:,q)=repmat(c.reset,1,numel(q));
        noise=randn(4,m,c.Ts); draws=rand(m,c.Ts);
    end
    a=mod(h,c.Ts)+1; h=h+1;
    g=reshape(noise(:,:,a),4,m); nu=[c.sigma1*g(1,:);C*g(2:4,:)];
    newTheta=theta; steps=steps+active;
    for i=1:2
        id=find(active & theta==i);
        if isempty(id), continue; end
        ix=[id id+m]; x0=x(:,ix); n=numel(id);
        V=[U(:,:,i);W(:,:,i)]*x0+nu(:,[id id]);
        mu=x0(5:6,:); mu(i,:)=V(1,:);
        xn=[A*x0(1:4,:)+B*mu+G*V(2:4,:);mu];
        x(:,ix)=xn;
        keep=find(cnt(i,id)<L); t=id(keep);
        if ~isempty(t)
            cnt(i,t)=cnt(i,t)+1; pos=(t-1)*L+cnt(i,t);
            for arm=1:2
                jj=keep+(arm-1)*n;
                Z(:,pos,i,arm)=[x0(:,jj);V(:,jj)];
                Xn(:,pos,i,arm)=xn(:,jj);
            end
        end
        newTheta(id)=1+(draws(id,a).'>=c.Pi(i,1));
    end
    theta=newTheta; active=any(cnt<L,1);
end
assert(all(cnt(:)==L),'Incorrect per-mode counts.');
end

function showData(R)
M=R.mc; S=R.base;
fprintf('\nExperiment 3 | (57)-(58) | maximum across the recorded batches\n');
fprintf('   Moment       reset every %d      batch start only      ratio\n',R.config.Ts);
labels={'z fourth','Phi second','Psi1 second','Psi2 second'};
for k=1:4
    fprintf('%12s %16.6g %20.6g %13.4g\n',labels{k},M.maxByArm(k,1),M.maxByArm(k,2),M.ratio(k));
end
fprintf('Baseline: min raw rank %d/55, max raw cond %.5g, max scaled cond %.5g\n',...
    min(S.rankPhi(:)),max(S.condPhi(:)),max(S.condScaled(:)));
fprintf('MC: %d raw matrices per arm, %d generated, %d retained per arm\n',...
    numel(M.j)*M.nTrials*2,M.totalPerArm,M.retainedPerArm);
for a=1:2
    fprintf('%s: min rank %d, deficient %d, max raw cond %.5g\n',...
       M.scheme{a},min(M.minRank(:,a)),sum(M.rankFailures(:,a)),max(M.maxCond(:,a)));
end
fprintf('At j=0 the median of the per-trial maximum ||z|| is %.4f vs %.4f.\n',...
    M.firstBatchMedian(1),M.firstBatchMedian(2));
fprintf('At j=0 the batch-only maximum exceeded the periodic-reset maximum in %.1f%% of pairs.\n',...
    100*M.pairedFraction(1));
fprintf('Empirical moments are finite-record estimates. No gamma_R is inferred.\n');
end

function exportData(R)
out=R.outputDir; c=R.config; M=R.mc; C=R.cases;
n=numel(C); v=zeros(n,25); T=[]; U=[];
for k=1:n
    S=C(k); j=S.iter; x=S.config;
    v(k,:)=[k x.beta x.a x.b S.normX0 S.minP10 S.inCR S.rhoInitial S.firstStable ...
        S.firstHit S.lastEntry S.firstHitSteps S.nUpdates S.totalTransitions S.retained ...
        S.delta(end) S.maxErr1 S.maxErr2 S.rhoFree S.rhoPair min(S.rankPhi(:)) ...
        max(S.condPhi(:)) max(S.condScaled(:)) max(S.lsResidual(:)) S.bound.verified];
    T=[T; k+0*j j S.err1 S.err2 S.maxErrorHistory [NaN;S.delta] [0;S.steps] ...
        [0;cumsum(S.steps)] S.rhoHistory reshape(S.errP,[],4) reshape(S.errH,[],4)]; %#ok<AGROW>
    h=j(1:end-1);
    for i=1:2
        U=[U; k+0*h h h+1 i+0*h S.steps S.rollouts S.modeEnd S.rankPhi(:,i) ...
            S.condPhi(:,i) S.sigmaMin(:,i) S.condScaled(:,i) S.lsResidual(:,i) ...
            S.minHuu(:,i) S.minEigHww(:,i) S.batchMeanZ4(:,i) S.batchPhi2(:,i) ...
            S.batchPsi2(:,i,1) S.batchPsi2(:,i,2) reshape(S.lemma1(:,i,:),[],3)]; %#ok<AGROW>
    end
end
writeCSV(out,'initialization.csv',['case,beta,a,b,X0_norm,min_eig_P10,in_CR,rho_initial_w0,' ...
    'first_stable,first_hit,last_entry,steps_to_hit,stop,generated,retained,last_delta,' ...
    'max_error_K1,max_error_K2,rho_final_w0,rho_final_pair,min_rank,max_cond_raw,' ...
    'max_cond_scaled,max_LS_residual,storage_test'],v);
writeCSV(out,'gain_errors.csv',['case,j,K1_mode1,K1_mode2,K2_mode1,K2_mode2,max_error,' ...
    'max_gain_change,steps,cumulative_steps,rho_w0,rho_pair,P1_mode1,P1_mode2,P2_mode1,' ...
    'P2_mode2,H1_mode1,H1_mode2,H2_mode1,H2_mode2'],T);
writeCSV(out,'training_batches.csv',['case,policy_j,update,mode,generated,rollouts,next_mode,' ...
    'rank_Phi,cond_Phi,sigma_min_Phi,cond_scaled,rel_LS_residual,M1,min_eig_M2,' ...
    'sample_mean_z4,Phi2,Psi1_2,Psi2_2,lemma1_K1,lemma1_K2,lemma1_H'],U);
for k=0:n
    if k==0, S=R.ref; else, S=C(k); end
    for i=1:2
        g=[S.K1(:,:,i);S.K2(:,:,i)];
        a=[k*ones(4,1),i*ones(4,1),[1;2;2;2],[1;1;2;3],g];
        if k==0 && i==1, v=a; else, v=[v;a]; end %#ok<AGROW>
    end
end
writeCSV(out,'gains.csv','case,mode,p,row,e1,r1,e2,r2,mu1_prev,mu2_prev',v);
J=M.j; N=numel(J); L=c.L; m=M.nTrials;
v=zeros(2*N,17); w=zeros(4*N,9); z=zeros(4*N*L,6); d=zeros(4*N*m,14);
for a=1:2
    ii=(a-1)*N+(1:N);
    v(ii,:)=[a+0*J J M.maxZ4(:,a) M.maxZ4Mode(:,a) M.maxZ4Slot(:,a) M.maxZ4SE(:,a) ...
        M.maxPhi2(:,a) M.maxPsi2(:,:,a) M.minRank(:,a) M.rankFailures(:,a) ...
        M.medianCond(:,a) M.maxCond(:,a) M.minSigma(:,a) mean(M.steps,2) ...
        max(M.steps,[],2) max(max(M.batchMaxZ(:,:,:,a),[],3),[],2)];
    for i=1:2
        off=(a-1)*2+i-1; ii=off*N+(1:N);
        w(ii,:)=[a+0*J J i+0*J M.phi2(:,i,a) M.phi2SE(:,i,a) reshape(M.psi2(:,i,:,a),N,2) reshape(M.psi2SE(:,i,:,a),N,2)]; 
        ii=off*N*L+(1:N*L);
        z(ii,:)=[a+zeros(N*L,1) repmat(J,L,1) i+zeros(N*L,1) ...
            kron((1:L).',ones(N,1)) reshape(M.z4(:,:,i,a),[],1) reshape(M.z4SE(:,:,i,a),[],1)];
        ii=off*N*m+(1:N*m);
        d(ii,:)=[a+zeros(N*m,1) repmat(J,m,1) i+zeros(N*m,1) ...
            kron((1:m).',ones(N,1)) M.steps(:) M.startMode(:) M.endMode(:) ...
            reshape(M.rankPhi(:,:,i,a),[],1) reshape(M.condPhi(:,:,i,a),[],1) ...
            reshape(M.sigmaMin(:,:,i,a),[],1) reshape(M.batchMaxZ(:,:,i,a),[],1) ...
            reshape(M.batchPhi2(:,:,i,a),[],1) reshape(M.batchPsi2(:,:,i,1,a),[],1) ...
            reshape(M.batchPsi2(:,:,i,2,a),[],1)];
    end
end
writeCSV(out,'reset_comparison.csv',['policy_j,median_max_z_periodic,median_max_z_batch_only,' ...
    'median_paired_ratio,frac_larger_without_periodic_reset'],...
    [J M.medianMaxZ M.medianPairedRatio M.pairedFraction]);
writeCSV(out,'moment_peaks.csv',['metric,periodic_value,periodic_j,periodic_pointwise_SE,' ...
    'batch_only_value,batch_only_j,batch_only_pointwise_SE,ratio_of_maxima'],...
    [(1:4).' M.maxByArm(:,1) M.peakJ(:,1) M.peakSE(:,1) M.maxByArm(:,2) ...
     M.peakJ(:,2) M.peakSE(:,2) M.ratio]);
writeCSV(out,'moments.csv',['arm,policy_j,max_E_z4,peak_mode,peak_slot,slot_SE,max_E_Phi2,' ...
    'max_E_Psi1_2,max_E_Psi2_2,min_rank,rank_failures,median_cond,max_cond,min_sigma,' ...
    'mean_steps,max_steps,largest_observed_norm_z'],v);
writeCSV(out,'regression_moments.csv','arm,policy_j,mode,E_Phi2,SE_Phi2,E_Psi1_2,E_Psi2_2,SE_Psi1_2,SE_Psi2_2',w);
writeCSV(out,'sample_moments.csv','arm,policy_j,mode,slot,E_z4,SE_z4',z);
writeCSV(out,'paired_batches.csv',['arm,policy_j,mode,trial,steps,initial_mode,next_mode,' ...
    'rank,cond_raw,sigma_min,max_z_norm,Phi2,Psi1_2,Psi2_2'],d);
end

function writeCSV(out,name,head,data)
fid=fopen(fullfile(out,name),'w'); assert(fid>=0,'Cannot open CSV output.');
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',head);
fmt=[repmat('%.16g,',1,size(data,2)-1) '%.16g\n'];
fprintf(fid,fmt,data.');
end

function compactSummary(R)
% Periodic reset, arm 1. Maxima of trial averages are taken over j only.
% A single row per scheduling mode also keeps the raw SVD statistics clear.
M=R.mc; out=R.outputDir;
tab=zeros(2,7);
for i=1:2
    rk=M.rankPhi(:,:,i,1); cn=M.condPhi(:,:,i,1);
    tab(i,:)=[i min(rk(:)) median(cn(:)) max(cn(:)) max(M.phi2(:,i,1))...
        max(M.psi2(:,i,1,1)) max(M.psi2(:,i,2,1))];
end
writeCSV(out,'regression_summary.csv',['scheduled_actuator,min_rank,median_cond2,max_cond2,' ...
    'peak_mean_Phi_F_squared,peak_mean_Psi1_squared,peak_mean_Psi2_squared'],tab);
writeCSV(out,'plot_C3_iterations.csv','j,peak_empirical_fourth_root',...
    [M.j(:) M.maxZ4(:,1).^0.25]);
v=reshape(max(M.z4(1,:,:,:),[],3),R.config.L,2).^0.25;
writeCSV(out,'plot_C3_samples.csv','retained_index,periodic_L4,batch_start_only_L4',...
    [(1:R.config.L).' v]);
fid=fopen(fullfile(out,'regression_summary.tex'),'w');
assert(fid>=0,'Cannot open LaTeX table file.');
closer=onCleanup(@() fclose(fid)); %#ok<NASGU>
header={'\begin{table}[t]','\centering\footnotesize',...
    '\caption{Regression diagnostics under periodic resetting.}',...
    '\label{tab:agv_regression}',...
    '\begin{tabular}{lrr}','\hline',...
    'Statistic & $i=1$ & $i=2$ \\','\hline'};
for k=1:numel(header), fprintf(fid,'%s\n',header{k}); end
desc={'Minimum rank of $\Phi_i$',...
    'Median $\kappa_2(\Phi_i)$','Maximum $\kappa_2(\Phi_i)$',...
    '$\max_j \widehat{\mathrm{E}}\|\Phi_i^{(j)}\|_{\mathrm{F}}^2$',...
    '$\max_j \widehat{\mathrm{E}}\|\Psi_{1,i}^{(j)}\|^2$',...
    '$\max_j \widehat{\mathrm{E}}\|\Psi_{2,i}^{(j)}\|^2$'};
for k=1:6
    fprintf(fid,'%s & %s & %s %s\n',desc{k},texValue(tab(1,k+1)),texValue(tab(2,k+1)),'\\');
end
fprintf(fid,'%s\n','\hline','\end{tabular}','\end{table}');
end

function s=texValue(v)
if abs(v)<1000
    s=sprintf('%.3g',v);
else
    % Format the exponent separately so that it has no leading zero.
    parts=strsplit(sprintf('%.2e',v),'e');
    s=['$' parts{1} '\times 10^{' num2str(str2double(parts{2})) '}$'];
end
end

function makeFigures(R)
% All panel coordinates are normalized. Data are neither smoothed nor
% extrapolated. A star is placed on the iteration axis at the true stop.
S=R.base; M=R.mc; c=R.config; N=S.nUpdates; t=S.iter;
blue=[.045 .29 .49]; red=[.76 .285 .065]; star=[.00 .48 .31];
isOct=exist('OCTAVE_VERSION','builtin')~=0;
J=stopFromChanges(S);
assert(J==N && t(end)==J,'Stored stopping index and gain-change criterion disagree.');
fprintf('Star at j = %d. Axis ends at j = %d. First error below %g at j = %g.\n',...
    J,J+5,c.compareTol,S.firstHit);
% C1: show only the computed error at each learning iteration.
j=t(:);
assert(isequal(j,(0:J).') && isequal(size(S.err1),[J+1 2]) && ...
    isequal(size(S.err2),[J+1 2]),'Check the gain error histories.');
f=paperFigure('Gain errors relative to the Nash equilibrium',7.1,2.77);
ink=[.10 .10 .10]; font='Times New Roman';
for p=1:2
    ax=paperAxis(f,[.091+(p-1)*.49 .310 .392 .572]);
    set(ax,'Tag',sprintf('Gain%d',p));
    if p==1, y=S.err1; cap='(a) Control gain'; else, y=S.err2; cap='(b) Disturbance gain'; end
    % Points are values at integer j, not continuous-time trajectories.
    % Plot the open squares first so both modes remain visible near zero.
    gainMarker(ax,j,y(:,2),red,'s','none',2.7,.6,'Actuator2');
    gainMarker(ax,j,y(:,1),blue,'o',blue,1.8,.25,'Actuator1');
    peak=max(y(:)); if peak==0, peak=1; end
    xlim(ax,[0 J+5]); ylim(ax,[0 1.10*peak]);
    d=niceStep(J);
    set(ax,'XTick',unique([0:d:J-.58*d J]));
    title(ax,cap,'FontWeight','normal','FontSize',10.3);
    if isOct
        xlabel(ax,'Learning iteration j','FontSize',9.5);
        ylabel(ax,sprintf('K%d error (Frobenius norm)',p),'FontSize',9.5);
    else
        xlabel(ax,'Learning iteration {\it j}','FontSize',9.5,'Interpreter','tex');
        label=sprintf('$\\|K_{%d,i}^{(j)}-K_{%d,i}^{*}\\|_{\\mathrm{F}}$',p,p);
        ylabel(ax,label,'Interpreter','latex','FontSize',11);
    end
    if ~isOct && isprop(ax,'Toolbar') && ~isempty(ax.Toolbar), ax.Toolbar.Visible='off'; end
    % A stop on the horizontal axis is not a zero-error observation.
    hs=stopStar(ax,J,0,star,9); set(hs,'Tag','StopMarker');
end
% A single shared key, centered below both x-axis labels.
key=axes('Parent',f,'Units','normalized','Position',[0 .005 1 .105],...
    'Visible','off','XLim',[0 1],'YLim',[0 1],'Color','w','Tag','SharedLegend');
hold(key,'on');
keys={'Actuator 1 selected','Actuator 2 selected',sprintf('Stopping iteration (j = %d)',J)};
x=[.138 .383 .634];
for k=1:3
    if k==1
        gainMarker(key,x(k),.5,blue,'o',blue,5,.45,'Actuator1Key');
    elseif k==2
        gainMarker(key,x(k),.5,red,'s','none',5,.9,'Actuator2Key');
    else
        stopStar(key,x(k),.5,star,9);
    end
    text(key,x(k)+.023,.5,keys{k},'FontName',font,'FontSize',9.5,'Tag','LegendLabel',...
        'Interpreter','tex','Color',ink,'VerticalAlignment','middle');
end
set(f,'CurrentAxes',ax);
savePlot(f,R.outputDir,'C1_GainConvergence');

% One panel only. Stars and circles encode different, explicitly named events.
f=paperFigure('Effect of initialization',4.36,2.46);
ax=paperAxis(f,[.294 .215 .675 .644]);
set(ax,'Tag','InitializationData');
order=[2 3 1 4 5]; y=5:-1:1;
j1=[R.cases(order).firstHit]; j2=[R.cases(order).nUpdates];
labels=cell(1,5); jmax=max(j2);
for k=1:5
    b=R.cases(order(k)); assert(j2(k)==stopFromChanges(b));
    if ~any(b.K10(:)), status='zero'; else, status=lower(b.initialClass); end
    if isOct, labels{k}=sprintf('beta = %g, %s',b.config.beta,status);
    else, labels{k}=['\beta = ' num2str(b.config.beta) ', ' status]; end
    if isfinite(j1(k))
        plot(ax,[j1(k),j2(k)],[y(k),y(k)],'-','Color',[.54 .57 .58],'LineWidth',.85);
        text(ax,j1(k)-.035*jmax,y(k),sprintf('%d',j1(k)),...
            'HorizontalAlignment','right','VerticalAlignment','middle','FontSize',8,'Color',blue);
    end
    text(ax,j2(k)+.035*jmax,y(k),sprintf('%d',j2(k)),...
        'HorizontalAlignment','left','VerticalAlignment','middle','FontSize',8,'Color',star);
end
plot(ax,j1,y,'o','MarkerSize',5,'Color',blue,'MarkerFaceColor','w','LineWidth',1.05);
stopStar(ax,j2,y,star,7.5);
set(ax,'YTick',1:5,'YTickLabel',fliplr(labels),'TickLength',[.008 .008]);
xlim(ax,[0 jmax*1.17]); ylim(ax,[.38 5.57]); d=niceStep(jmax);
set(ax,'XTick',unique([0:d:jmax-.5*d jmax]));
xlabel(ax,'Learning iteration j');
% C2: make the legend band exactly as wide as the data axes.
% This leaves the space reserved for the beta labels outside the band.
pos=get(ax,'Position');
top=axes('Parent',f,'Units','normalized',...
    'Position',[pos(1) pos(2)+pos(4)+.010 pos(3) .104],...
    'Visible','off','XLim',[0 1],'YLim',[0 1],'Color','w',...
    'Tag','InitializationLegend');
hold(top,'on');
% Equal-width columns: the icon and the label move together.
xIcon=[.090 .590]; gap=.055; yc=.50;
plot(top,xIcon(1),yc,'o','MarkerSize',5,'Color',blue,...
    'MarkerFaceColor','w','LineWidth',1.05);
stopStar(top,xIcon(2),yc,star,7.5);
legendText={sprintf('First error < %g',c.compareTol),'Stopping iteration'};
for k=1:2
    text(top,xIcon(k)+gap,yc,legendText{k},'FontSize',8.4,...
        'FontName','Times New Roman','HorizontalAlignment','left',...
        'VerticalAlignment','middle','Interpreter','none',...
        'Color',[.11 .11 .11],'Tag','InitializationLabel');
end
if ~isOct && isprop(ax,'Toolbar') && ~isempty(ax.Toolbar), ax.Toolbar.Visible='off'; end
set(f,'CurrentAxes',ax);
savePlot(f,R.outputDir,'C2_Initialization');

% Both panels use the fourth root AFTER averaging across trials. Entries
% in M.z4 are raw pointwise fourth moments indexed by (j+1,ell,i,arm).
f=paperFigure('State-action data and reset comparison',7.1,2.48);
j=M.j(:); w=M.maxZ4(:,1).^0.25;
ax=paperAxis(f,[.085 .218 .386 .66]);
plot(ax,j,w,'-','LineWidth',1.12,'Color',blue);
xlim(ax,[0 max(1,j(end))]); ylim(ax,[0 1.09*max(w)]);
set(ax,'XTick',0:niceStep(j(end)):j(end)); xlabel(ax,'Learning iteration j');
title(ax,'(a) Periodic resets during learning','FontWeight','normal');
yLabelText = 'Fourth root of peak moment';
ylabel(ax, yLabelText, 'Interpreter', 'none', 'FontSize', 9);
ax=paperAxis(f,[.577 .218 .397 .66]);
v=reshape(max(M.z4(1,:,:,:),[],3),c.L,2).^0.25;
[h1,h2]=twoLines(ax,(1:c.L).',v,blue,red);
title(ax,'(b) Reset comparison at j = 0','FontWeight','normal');
xlim(ax,[1 c.L]); ylim(ax,[0 1.09*max(v(:))]);
set(ax,'XTick',unique([1 round(c.L*(1:4)/4)]));
if isOct
    xlabel(ax, 'Retained sample index');
else
    xlabel(ax, 'Retained sample index $\ell$', 'Interpreter', 'latex');
end
ylabel(ax, yLabelText, 'Interpreter', 'none', 'FontSize', 9);
lg=legend(ax,[h1 h2],{sprintf('Every %d steps',c.Ts),'Batch start only'},'Location','northwest');
plainLegend(lg);
savePlot(f,R.outputDir,'C3_DataBoundedness');
end

function J=stopFromChanges(S)
n=S.config.consecutive;
flags=double(S.delta(:)<S.config.tol);
hit=find(filter(ones(n,1),1,flags)==n,1,'first');
assert(~isempty(hit),'The gain-change stopping criterion was never met.');
J=hit;
end

function d=niceStep(n)
s=[1 2 5 10 20 25 30 40 50 60 100 200 250 500 1000 2000];
[~,i]=min(abs(s-n/5)); d=s(i);
end

function gainMarker(ax,x,y,col,shape,fillColor,sz,lw,tag)
if exist('OCTAVE_VERSION','builtin'), lw=1.9*lw; end
plot(ax,x,y,'LineStyle','none','Marker',shape,'MarkerSize',sz,...
    'Color',col,'MarkerFaceColor',fillColor,'MarkerEdgeColor',col,...
    'LineWidth',lw,'Clipping','off','Tag',tag);
end

function h=stopStar(ax,x,y,color,sz)
% Gnuplot draws 'p' as a pentagon. MATLAB draws a filled pentagram.
sym='p';
if exist('OCTAVE_VERSION','builtin'), sym='*'; end
h=plot(ax,x,y,sym,'LineStyle','none','MarkerSize',sz,...
    'MarkerFaceColor',color,'MarkerEdgeColor',color,'LineWidth',.8,'Clipping','off');
end

function f=paperFigure(name,w,h)
f=figure('Name',name,'NumberTitle','off','Color','w','Units','inches',...
    'Position',[.5 1 w*1.58 h*1.58],'PaperUnits','inches','PaperSize',[w h],...
    'PaperPosition',[0 0 w h],'PaperPositionMode','manual','InvertHardcopy','off');
end

function ax=paperAxis(f,pos)
ax=axes('Parent',f,'Units','normalized','Position',pos,'Color','w',...
    'XScale','linear','YScale','linear','XGrid','off','YGrid','off',...
    'XMinorGrid','off','YMinorGrid','off','TickDir','out','Box','off',...
    'FontName','Times New Roman','FontSize',9,'LineWidth',.68,...
    'XColor',[.11 .11 .11],'YColor',[.11 .11 .11],'TickLength',[.012 .012]);
hold(ax,'on');
end

function [h1,h2]=twoLines(ax,x,y,blue,red)
h1=plot(ax,x,y(:,1),'-','Color',blue,'LineWidth',1.35);
h2=plot(ax,x,y(:,2),'--','Color',red,'LineWidth',1.35);
end

function plainLegend(lg)
set(lg,'Box','off','Color','w','FontSize',8.4,'FontName','Times New Roman');
if isprop(lg,'ItemTokenSize'), set(lg,'ItemTokenSize',[19 10]); end
end

function savePlot(f,out,name)
if exist('OCTAVE_VERSION','builtin')
    hl=findall(f,'Type','line');
    for j=1:numel(hl)
        if numel(get(hl(j),'XData'))>10 && ~strcmp(get(hl(j),'LineStyle'),'none')
            set(hl(j),'LineWidth',2.3);
        end
        if strcmp(get(hl(j),'Marker'),'*'), set(hl(j),'LineWidth',2.5); end
    end
end
drawnow;
print(f,fullfile(out,[name '.pdf']),'-dpdf','-painters');
print(f,fullfile(out,[name '.png']),'-dpng','-r350');
end
