function D = AGV_SectionD_v4(source,outDir,seed,makePlots)
%AGV_SECTIOND_V4  Post-training evaluation for the three-AGV formation.
%   D = AGV_SectionD_v4;  % stand-alone, archived Section C gains at j=105
%   D = AGV_SectionD_v4(R);  % use the actual result of AGV_SectionC_v4
%   D = AGV_SectionD_v4('path/to/SectionC.mat');
%   D = AGV_SectionD_v4(R,'my_results',42,true);
%   D = AGV_SectionD_v4([],'numeric_only',42,false);
%
% No toolboxes required. The file or R takes precedence over the snapshot.
% No exploration, resets, or policy improvement during closed-loop operation.
% The illustrated trajectory and second moments use BOTH learned policies.
% The J1 comparison fixes the Nash disturbance feedback K2* for both controls.
% The scheduling comparison uses w=0. Only the test transition matrix
% changes along its horizontal axis. All control gains remain fixed.
% Two Theorem 1 designs use the actual Markov law and equal i.i.d. access.
% Their stability is evaluated under exactly the same channel as the learner.
% The model is used only for simulation, benchmarking and offline validation.
% All indices in CSV files start at k=0. mu(k) is held on [k*T,(k+1)*T).
if nargin<1, source=[]; end
if nargin<2 || isempty(outDir), outDir=fullfile(pwd,'AGV_SectionD_v4_results'); end
if nargin<3 || isempty(seed), seed=42; end
if nargin<4, makePlots=true; end
assert(isscalar(seed) && seed==fix(seed) && seed>=1 && seed<2^32,'Use a positive 32-bit seed.');
outDir=char(outDir);
if ~exist(outDir,'dir'), mkdir(outDir); end
[c,K1,K2,jstop,origin,oldref]=readRun(source);
c.seed=seed;
assert(abs(c.Pi(1,1)-c.Pi(2,2))<1e-12 && c.Pi(1,1)>0 && c.Pi(1,1)<1,...
    'This comparison is for symmetric, irreducible two-mode scheduling.');
c.xi0=c.reset(:);                   % initial condition, applied ONCE at k=0
c.sampleSeconds=12; c.momentSeconds=30;
c.N=round(c.sampleSeconds/c.T); c.Nm=round(c.momentSeconds/c.T);
c.sampleSeconds=c.N*c.T; c.momentSeconds=c.Nm*c.T;
g=[c.T^2/2;c.T];
A=kron(eye(2),[1 c.T;0 1]);
B=kron([-1 0;1 -1],g);
G=kron([1 -1 0;0 1 -1],g);
ref=theorem1(A,B,G,c);
if ~isempty(oldref)
    assert(norm(oldref.K1(:)-ref.K1(:))<1e-8 && norm(oldref.K2(:)-ref.K2(:))<1e-8,...
        'The supplied Section C model-based gains do not match this AGV model.');
end
% These four distinct evaluations prevent a change in the disturbance policy
% from being counted as a change in the control performance.
pair=evaluate(ref,c,K1,K2);
free=evaluate(ref,c,K1,zeros(size(K2)));
fixed=evaluate(ref,c,K1,ref.K2);
nash=evaluate(ref,c,ref.K1,ref.K2);
assert(norm(nash.P(:)-ref.P1(:))/norm(ref.P1(:))<1e-9,'Nash cost cross-check failed.');
trajectory=simulate(c,A,B,G,K1,K2,pair.F);
moments=propagate(c,pair);
cost=compareCosts(c,K1,ref,fixed);
schedule=compareScheduling(A,B,G,c,ref,K1,free);
% Keep the disturbance-free test separate from the learned pair.
assert(abs(schedule.nominal(1)-free.rho)<1e-10,'Inconsistent nominal spectral radius.');
D=struct('config',c,'origin',origin,'outputDir',outDir,'jstop',jstop,...
    'K1',K1,'K2',K2,'ref',ref,'pair',pair,'free',free,'fixed',fixed,...
    'nash',nash,'path',trajectory,'moments',moments,'cost',cost,'schedule',schedule);
writeResults(D);
save(fullfile(outDir,'SectionD.mat'),'D','-v7');
if makePlots
    paperFigures(D);                % four separate manuscript figures
    writeFigureTeX(D);
    writeSection(D);
end
fprintf('\nSection D  |  %s  |  j = %d, gamma = %g\n',origin,jstop,c.gamma);
fprintf('Second-moment spectral radii\n');
fprintf('  Learned pair                 %.9f\n  Learned control, w = 0       %.9f\n',pair.rho,free.rho);
fprintf('  Learned control, K2*         %.9f\n  Model-based pair             %.9f\n',fixed.rho,nash.rho);
fprintf('J1 comparison at fixed K2*       (gaps in percent)\n');
fprintf(' i     Nash cost    Learned cost      Gap (xi0)    Max over xi\n');
fprintf('%2d   %12.8f   %12.8f    %11.7f    %11.7f\n',cost.rows.');
fprintf('RMS norm of xi at %.1f s for initial modes 1 and 2: %.7g, %.7g\n',...
    c.momentSeconds,moments.rmsXi(end,:));
h=trajectory.longest;
fprintf('Sample path, seed %d: actuator %d selected for %d steps on [%.2f,%.2f) s.\n',...
    c.seed,h.active,h.length,h.t0,h.t1);
fprintf('Actuator %d held at %.8g m/s^2. Max. hold mismatch = %.3g.\n',...
    h.held,h.value,trajectory.maxHoldError);
idx=2*h.held-1;
fprintf('Spacing error e%d over this interval: %+.6f to %+.6f m.\n',h.held,...
    trajectory.xi(h.k0+1,idx),trajectory.xi(h.kEnd+2,idx));
fprintf('RMS norm of spacing errors at t = %.1f s [m]: %.7g, %.7g\n',...
    c.momentSeconds,moments.rmsSpacing(end,:));
fprintf('\nFrozen controllers, w = 0. Columns: learned, Markov reference, iid design\n');
fprintf('  iid test, p11=p22=0.50       %10.7f  %10.7f  %10.7f\n',schedule.iidTest);
fprintf('  nominal test, p11=p22=%.2f   %10.7f  %10.7f  %10.7f\n',c.Pi(1,1),schedule.nominal);
fprintf('  Largest |rho(learned)-rho(Markov reference)| on grid: %.4g\n',schedule.maxGridDifference);
fprintf('  Largest relative J1 gap across nonzero initial states and modes: %.7g %%\n',...
    max(cost.rows(:,5)));
fprintf('Output folder: %s\n',outDir);
end

function [c,K1,K2,j,origin,oldref]=readRun(source)
oldref=[];
if isempty(source)
    c=struct('T',0.1,'Pi',[0.8 0.2;0.2 0.8],'gamma',13,...
        'Q',diag([4 1 4 1 .1 .1]),'reset',[.5;0;-.3;0;0;0],'firstMode',1);
    j=105; origin='Archived Section C baseline (Octave 9.4.0)';
    [K1,K2]=archivedGains();
else
    if isstruct(source)
        R=source; origin='Section C structure';
    else
        S=load(char(source),'R');
        assert(isfield(S,'R'),'Supply a SectionC.mat containing the variable R.');
        R=S.R; origin='Section C MAT file';
    end
    if isfield(R,'base'), run=R.base; else, run=R; end
    if isfield(R,'config'), c=R.config; else, c=run.config; end
    if isfield(R,'ref'), oldref=R.ref; end
    K1=run.K1; K2=run.K2; j=run.nUpdates;
end
assert(isequal(size(K1),[1 6 2]) && isequal(size(K2),[3 6 2]) && ...
    all(isfinite([K1(:);K2(:)])),'Invalid Section C gains.');
assert(c.T>0 && c.gamma>0 && numel(c.reset)==6 && norm(c.reset)>0 && ...
    any(c.firstMode==[1 2]) && isequal(size(c.Pi),[2 2]) && ...
    all(c.Pi(:)>=0) && norm(sum(c.Pi,2)-1,inf)<1e-12 && ...
    isequal(size(c.Q),[6 6]) && norm(c.Q-c.Q.','fro')<1e-10 && ...
    min(eig(c.Q))>0,'Check the AGV configuration.');
end

function [K1,K2]=archivedGains()
% Full precision from R.base in the Section C run, beta=60, seed=42,
% stopping tolerance 1e-4 for five consecutive updates. No reference gains.
K1(:,:,1) = [ ...
    0.39839433016747677 0.91734768583148074 -0.11615215535421491 -0.13804605390549507 -2.8700753865778261e-16 0.034503171085803676];
K1(:,:,2) = [ ...
    0.24129523179243062 0.6883598364480854 0.62336180517855955 1.1602007469783107 0.14245641433685138 -2.8579533882216679e-14];
K2(:,:,1) = [ ...
    0.041980736570436127 0.068958545882907368 0.020125237224513197 0.040369745856947796 -1.6383921568986016e-15 -0.029486101509244047; ...
    -0.025433028078167986 -0.027798194793227964 0.01925330462228346 0.02228861407944879 1.8574535277355558e-15 -0.0097287530023081031; ...
    -0.016547708492266396 -0.041160351089679421 -0.03937854184679055 -0.062658359936395139 2.0277240103754357e-15 0.039214854511558657];
K2(:,:,2) = [ ...
    0.067824468680507413 0.12648616457057266 -0.0027388413849116543 0.0013939567227138705 -0.089292066313790247 1.2475062884870063e-15; ...
    -0.065835658623384544 -0.12466694423642298 0.0226350551992913 0.02125240563657383 0.098812564968097552 3.7180788533441171e-15; ...
    -0.001988810057145188 -0.001819220334146425 -0.019896213814421096 -0.022646362359263386 -0.0095204986542944924 2.7132820528371357e-15];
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

function E=evaluate(ref,c,K1,K2)
% Forward operator on joint (unnormalized) state/mode second moments.
F=zeros(6,6,2); stage=F;
for i=1:2
    F(:,:,i)=ref.Ai(:,:,i)+ref.B1i(:,:,i)*K1(:,:,i)+ref.B2*K2(:,:,i);
    stage(:,:,i)=c.Q+K1(:,:,i).'*K1(:,:,i);
end
L=kron(c.Pi.',eye(36))*blkdiag(kron(F(:,:,1),F(:,:,1)),kron(F(:,:,2),F(:,:,2)));
rho=max(abs(eig(L)));
assert(rho<1,'An evaluated policy has second-moment radius %.8g. Infinite-horizon evaluation stopped.',rho);
% The transpose L' acts on the two value matrices, stacked columnwise.
P=solveValue(L,stage); err=zeros(1,2);
for i=1:2
    S=c.Pi(i,1)*P(:,:,1)+c.Pi(i,2)*P(:,:,2);
    err(i)=norm(P(:,:,i)-stage(:,:,i)-F(:,:,i).'*S*F(:,:,i),'fro');
end
assert(max(err)<1e-8 && min(eig(P(:,:,1)))>0 && min(eig(P(:,:,2)))>0,...
    'Fixed-policy Lyapunov test failed.');
E=struct('F',F,'stage',stage,'L',L,'rho',rho,'P',P,'residual',max(err));
end

function P=solveValue(L,stage)
Y=reshape((eye(72)-L.')\stage(:),6,6,2);
P=(Y+permute(Y,[2 1 3]))/2;
end

function U=sampleUniforms(seed,N)
% Match MATLAB's positive-seed rng(seed,'twister') under Octave. Restore
% the caller's RNG state on return. No search over scheduling realizations.
if exist('OCTAVE_VERSION','builtin')
    old=rand('state'); guard=onCleanup(@()rand('state',old)); %#ok<NASGU>
    s=zeros(625,1,'uint32'); s(1)=uint32(seed);
    for a=2:624
        x=s(a-1);
        y=uint64(1812433253)*uint64(bitxor(x,bitshift(x,-30)))+uint64(a-1);
        s(a)=uint32(bitand(y,uint64(4294967295)));
    end
    s(625)=1; rand('state',s);
    U=rand(N,1);
else
    stream=RandStream('mt19937ar','Seed',double(seed));
    U=rand(stream,N,1);
end
if seed==42 && N>=3
    assert(norm(U(1:3)-[.3745401188473625;.9507143064099162;.7319939418114051],inf)<1e-13,...
        'The sample stream is different from the reference MT19937 stream.');
end
end

function a=simulate(c,A,B,G,K1,K2,F)
% Follow one Markov path from k=0. mu(k-1) is part of the current xi.
N=c.N; xx=zeros(6,N+1); xx(:,1)=c.xi0;
mu=zeros(2,N); u=zeros(N,1); w=zeros(3,N); theta=zeros(N,1);
theta(1)=c.firstMode; U=sampleUniforms(c.seed,N-1);
holdError=0; check=0;
for n=1:N
    i=theta(n); x=xx(:,n); u(n)=K1(:,:,i)*x; w(:,n)=K2(:,:,i)*x;
    mu(:,n)=x(5:6); mu(i,n)=u(n);
    xx(:,n+1)=[A*x(1:4)+B*mu(:,n)+G*w(:,n);mu(:,n)];
    if n<N, theta(n+1)=1+(U(n)>=c.Pi(i,1)); end
    check=max(check,norm(xx(:,n+1)-F(:,:,i)*x,inf));
    h=3-i; holdError=max(holdError,abs(mu(h,n)-x(4+h)));
end
assert(check<1e-10 && holdError<1e-12,'Physical and augmented trajectories disagree.');
starts=[1;find(diff(theta)~=0)+1]; lengths=diff([starts;N+1]);
[longest,ix]=max(lengths); first=starts(ix); active=theta(first);
last=first+longest-1;
s=struct('active',active,'held',3-active,'t0',(first-1)*c.T,'t1',last*c.T,...
    'length',longest,'value',mu(3-active,first),'k0',first-1,'kEnd',last-1);
a=struct('t',(0:N).'*c.T,'xi',xx.','theta',theta,'u',u,'mu',mu.',...
    'w',w.','uniforms',U,'longest',s,'maxHoldError',holdError,'maxModelError',check);
end

function m=propagate(c,pair)
% M_i(k)=E[xi_k xi_k' 1{theta_k=i} | xi0,theta0]. The trace of its
% sum over i gives the unconditional second moment for EACH initial mode.
m.t=(0:c.Nm).'*c.T; m.rmsXi=zeros(c.Nm+1,2);
m.rmsSpacing=m.rmsXi; m.rmsSpeed=m.rmsXi; m.rmsMu=m.rmsXi;
m.tailCheck=zeros(1,2);
for init=1:2
    M=zeros(6,6,2); M(:,:,init)=c.xi0*c.xi0.'; sumCost=0;
    for n=1:c.Nm+1
        V=M(:,:,1)+M(:,:,2);
        m.rmsXi(n,init)=sqrt(max(0,trace(V)));
        m.rmsSpacing(n,init)=sqrt(max(0,V(1,1)+V(3,3)));
        m.rmsSpeed(n,init)=sqrt(max(0,V(2,2)+V(4,4)));
        m.rmsMu(n,init)=sqrt(max(0,V(5,5)+V(6,6))); % previous input
        if n>c.Nm, break; end
        sumCost=sumCost+pair.stage(:).'*M(:);
        next=zeros(6,6,2);
        for i=1:2
            V=pair.F(:,:,i)*M(:,:,i)*pair.F(:,:,i).';
            for h=1:2, next(:,:,h)=next(:,:,h)+c.Pi(i,h)*V; end
        end
        M=next;
    end
    % Check finite accumulated cost plus the exact value of the remaining tail.
    J=c.xi0.'*pair.P(:,:,init)*c.xi0;
    m.tailCheck(init)=abs(sumCost+pair.P(:).'*M(:)-J)/J;
end
assert(max(m.tailCheck)<1e-9,'Second-moment recursion failed its independent cost check.');
end

function cost=compareCosts(c,K1,ref,fixed)
% For fixed K2*, the one-step excess cost equals dK' M1* dK.
% Its infinite sum = P(K1,K2*) - P1*. Solve it separately to avoid
% cancellation in very small relative performance losses.
stage=zeros(6,6,2);
for i=1:2
    V=c.Pi(i,1)*ref.P1(:,:,1)+c.Pi(i,2)*ref.P1(:,:,2);
    b=ref.B1i(:,:,i); dK=K1(:,:,i)-ref.K1(:,:,i);
    stage(:,:,i)=dK.'*(1+b.'*V*b)*dK;
end
loss=solveValue(fixed.L,stage);
cost.rows=zeros(2,5); cost.loss=loss; cost.check=zeros(2,1);
cost.maximizer=zeros(6,2);
for i=1:2
    P=ref.P1(:,:,i); Y=fixed.P(:,:,i); Z=loss(:,:,i); x=c.xi0;
    Jstar=x.'*P*x; Jlearn=x.'*Y*x;
    cost.check(i)=norm(Y-P-Z,'fro')/norm(P,'fro');
    % Generalized Rayleigh quotient over all nonzero augmented initial states.
    U=chol(P); H=U.'\Z/U;
    [V,L]=eig((H+H.')/2); ev=diag(L); [~,n]=max(ev);
    v=U\V(:,n); cost.maximizer(:,i)=v/norm(v);
    g=100*(x.'*Z*x)/Jstar; gmax=100*max(ev);
    assert(abs(gmax-100*((v.'*Y*v)/(v.'*P*v)-1))<1e-7,...
        'Maximum loss direction failed the direct cost check.');
    assert(min(ev)>-1e-10 && g<=gmax+1e-9 && cost.check(i)<1e-9,...
        'Relative-cost validation failed.');
    cost.rows(i,:)=[i,Jstar,Jlearn,g,gmax];
end
end

function writeResults(D)
p=D.path; out=D.outputDir; c=D.config; m=D.moments;
csvData(out,'states.csv','k,t_s,e1_m,r1_mps,e2_m,r2_mps,mu1_prev,mu2_prev',...
    [(0:c.N).',p.t p.xi]);
csvData(out,'actuation.csv','k,t_s,theta,u,mu1,mu2,w0,w1,w2',...
    [(0:c.N-1).',p.t(1:end-1) p.theta p.u p.mu p.w]);
csvData(out,'moments.csv',['k,t_s,rms_xi_initial1,rms_xi_initial2,rms_spacing_initial1,' ...
    'rms_spacing_initial2,rms_speed_initial1,rms_speed_initial2,rms_prev_input_initial1,rms_prev_input_initial2'],...
    [(0:c.Nm).',m.t m.rmsXi m.rmsSpacing m.rmsSpeed m.rmsMu]);
csvData(out,'costs.csv','initial_mode,nash_J1,learned_J1_fixed_K2star,gap_percent,max_gap_percent',D.cost.rows);
csvData(out,'diagnostics.csv',['j_stop,seed,gamma,rho_learned_pair,rho_learned_free,' ...
    'rho_learned_fixed_K2star,rho_nash,hold_error,model_error,moment_check,loss_check'],...
    [D.jstop c.seed c.gamma D.pair.rho D.free.rho D.fixed.rho D.nash.rho ...
    p.maxHoldError p.maxModelError max(m.tailCheck) max(D.cost.check)]);
b=D.schedule;
csvData(out,'scheduling.csv','p11_equal_p22,rho_learned,rho_markov_reference,rho_iid_design',...
    [b.q b.rho]);
csvData(out,'scheduling_gains.csv','design_1_learned_2_markov_3_iid,mode,e1,r1,e2,r2,mu1_prev,mu2_prev',...
    b.gainRows);
csvData(out,'max_gap_directions.csv','initial_mode,e1,r1,e2,r2,mu1_prev,mu2_prev',...
    [(1:2).' D.cost.maximizer.']);
s=p.longest; v=2*s.held-1;
csvData(out,'hold.csv','selected,held,start_s,end_exclusive_s,n_updates,held_mps2,e_start_m,e_end_m',...
    [s.active s.held s.t0 s.t1 s.length s.value p.xi(s.k0+1,v) p.xi(s.kEnd+2,v)]);
f=openText(out,'TableD.tex'); guard=onCleanup(@()fclose(f)); %#ok<NASGU>
emit(f,{'% The two gap columns are dimensionless fractions in units of 10^{-5}.',...
    '\begin{table}[!t]','\centering','\caption{Control cost under the equilibrium disturbance policy.}',...
    '\label{tab:agv_cost}','\footnotesize','\renewcommand{\arraystretch}{1.12}',...
    '\setlength{\tabcolsep}{4pt}','\begin{tabular}{@{}crrrr@{}}','\hline',...
    ' & \multicolumn{2}{c}{Infinite-horizon cost} & \multicolumn{2}{c}{Relative gap ($10^{-5}$)} \\',...
    '\cline{2-3}\cline{4-5}',...
    '$\theta_0$ & Nash & Learned & At $\xi_0$ & Maximum \\','\hline'});
for i=1:2
    z=D.cost.rows(i,:);
    % Percent x 1000 = dimensionless gap x 10^5.
    fprintf(f,'%d & %.5f & %.5f & %s & %s %s\n',z(1),z(2),z(3),...
        gapString(1000*z(4)),gapString(1000*z(5)),'\\');
end
emit(f,{'\hline','\end{tabular}','\end{table}'});
end

function s=gapString(x)
if x>=.01 && x<1000
    s=sprintf('%.3f',x);
else
    s=sprintf('%.3g',x);
end
end

function writeFigureTeX(D)
f=openText(D.outputDir,'FigureD.tex'); guard=onCleanup(@()fclose(f)); %#ok<NASGU>
emit(f,{'% Requires graphicx and amsmath. Four independent figures.',...
    '\begin{figure*}[!t]','\centering',...
    '\includegraphics[width=\textwidth]{FigD1_Formation.pdf}',...
    ['\caption{Formation response under the learned policies at $j=' num2str(D.jstop) '$: ' ...
     '(a) spacing errors and (b) relative velocities on a sample Markov path.}'],...
    '\label{fig:agv_formation}','\end{figure*}',...
    '\begin{figure}[!t]','\centering',...
    '\includegraphics[width=\columnwidth]{FigD2_Actuation.pdf}',...
    ['\caption{Applied commands and actuator selections on the same sample path. ' ...
     'Shading marks the longest consecutive selection of one actuator.}'],...
    '\label{fig:agv_actuation}','\end{figure}',...
    '\begin{figure}[!t]','\centering',...
    '\includegraphics[width=\columnwidth]{FigD3_RMS.pdf}',...
    ['\caption{RMS spacing-error norm, ' ...
     '$({\mathbb E}[e_1^2+e_2^2\mid\xi_0,\theta_0=i])^{1/2}$, ' ...
     'under the learned policies for both initial modes.}'],...
    '\label{fig:agv_rms}','\end{figure}',...
    '\begin{figure}[!t]','\centering',...
    '\includegraphics[width=\columnwidth]{FigD4_Scheduling.pdf}',...
    ['\caption{Second-moment spectral radius for fixed control gains under ' ...
     'varying $p_{11}=p_{22}$ with $w=0$. The vertical line marks the nominal ' ...
     'probability and the horizontal line marks the stability boundary.}'],...
    '\label{fig:agv_scheduling}','\end{figure}'});
end

function f=openText(out,name)
[f,msg]=fopen(fullfile(out,name),'wt'); assert(f>=0,'%s',msg);
end

function emit(f,lines)
for k=1:numel(lines), fprintf(f,'%s\n',lines{k}); end
end

function csvData(out,name,head,data)
f=openText(out,name); guard=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'%s\n',head);
fmt=[repmat('%.16g,',1,size(data,2)-1) '%.16g\n'];
fprintf(f,fmt,data.');
end


function b=compareScheduling(A,B,G,c,ref,K1,free)
% Compare policies for a symmetric two-mode chain with stationary law [1/2 1/2].
% Both model-based benchmarks solve exactly the SAME game. The only design
% change is the transition matrix. Even the iid design still observes theta_k.
% For the test, w=0 for all designs. No Riccati solve or learning in the sweep.
ci=c; ci.Pi=ones(2)/2;
iid=theorem1(A,B,G,ci);
b.iidK1=iid.K1; b.iidK2=iid.K2;
b.iidResiduals=[max(iid.riccatiResidual(:)) max(iid.gainResidual(:))];
b.nominalQ=c.Pi(1,1);
b.q=unique([linspace(.50,.90,81).'; b.nominalQ]);
b.rho=zeros(numel(b.q),3);
b.gainRows=zeros(6,8); b.testLaw=c.Pi; b.iidLaw=ci.Pi;
Ks={K1,ref.K1,iid.K1}; check=0;
for d=1:3
    K=Ks{d}; F=zeros(6,6,2);
    for i=1:2
        F(:,:,i)=ref.Ai(:,:,i)+ref.B1i(:,:,i)*K(:,:,i);
        b.gainRows(2*(d-1)+i,:)=[d i K(:,:,i)];
    end
    if d==1, assert(norm(F(:)-free.F(:))<1e-11); end
    W=blkdiag(kron(F(:,:,1),F(:,:,1)),kron(F(:,:,2),F(:,:,2)));
    for k=1:numel(b.q)
        v=b.q(k); Pi=[v 1-v;1-v v];
        L=kron(Pi.',eye(36))*W;
        b.rho(k,d)=max(abs(eig(L)));
    end
    % Independent reduction for iid access: after one transition, the
    % current mode is independent of the state. Check its 36 x 36 recursion.
    iidRadius=max(abs(eig((kron(F(:,:,1),F(:,:,1))+kron(F(:,:,2),F(:,:,2)))/2)));
    check=max(check,abs(iidRadius-b.rho(b.q==.5,d)));
end
b.iidCheck=check;
b.nominal=b.rho(b.q==b.nominalQ,:);
b.iidTest=b.rho(b.q==.5,:);
b.maxGridDifference=max(abs(b.rho(:,1)-b.rho(:,2)));
assert(check<1e-9,'Independent iid moment check failed.');
end

function paperFigures(D)
% Four independent figures. Shading and its duration appear ONLY in FigD2.
p=D.path; m=D.moments; c=D.config;
col=[.045 .29 .49;.76 .285 .065]; styles={'-','--'};

% FigD1: physical formation response on a single learned-policy path.
f=paperCanvas('Formation response',7.15,2.85);
a=newAxis(f,[.09 .23 .385 .64]);
b=newAxis(f,[.59 .23 .385 .64]);
responsePanel(a,p,p.xi(:,[1 3]),'Spacing error (m)',col,.115);
responsePanel(b,p,p.xi(:,[2 4]),'Relative velocity (m/s)',col,.125);
labels(a,'(a) Spacing errors','Time (s)','Spacing error (m)');
labels(b,'(b) Relative velocities','Time (s)','Relative velocity (m/s)');
set(a,'XTick',0:2:c.sampleSeconds); set(b,'XTick',0:2:c.sampleSeconds);
smallKey(a,col,{'Follower 1','Follower 2'},.61,.85);
smallKey(b,col,{'Follower 1','Follower 2'},.61,.85);
drawnow; saveFigure(f,fullfile(D.outputDir,'FigD1_Formation'));

% FigD2: applied inputs and the actual selection sequence.
f=paperCanvas('Applied commands and scheduling',5.15,3.55);
a=newAxis(f,[.16 .38 .80 .49]);
set(a,'XLim',[0 p.t(end)],'YLim',includeZero(p.mu,.16),...
    'XTick',0:2:c.sampleSeconds);
shadeHold(a,p);
for i=1:2
    [tx,y]=stairs(p.t,[p.mu(:,i);p.mu(end,i)]);
    curve(a,tx,y,col(i,:),styles{i});
end
ylabel(a,'Acceleration (m/s^2)','FontSize',fs(8.7));
title(a,'Applied commands','FontWeight','normal','FontSize',fs(9.5));
smallKey(a,col,{'Actuator 1','Actuator 2'},.72,.88);
labelHold(a,p);
scheduleStrip(f,[.16 .14 .80 .13],p,col);
drawnow; saveFigure(f,fullfile(D.outputDir,'FigD2_Actuation'));

% FigD3: exact RMS spacing response for both initial modes.
f=paperCanvas('Mean-square spacing response',3.65,2.75);
a=newAxis(f,[.18 .23 .77 .67]);
h=cell(1,2);
for i=1:2, h{i}=curve(a,m.t,m.rmsSpacing(:,i),col(i,:),styles{i}); end
set(a,'XLim',[0 m.t(end)],'XTick',0:5:m.t(end),...
    'YLim',[0 1.15*max(m.rmsSpacing(:))]);
xlabel(a,'Time (s)','FontSize',fs(8.7));
ylabel(a,'RMS spacing error (m)','FontSize',fs(8.7));
legend(a,[h{:}],{'Initial mode 1','Initial mode 2'},'Location','northeast',...
    'Orientation','vertical','Box','off','FontName',get(a,'FontName'),'FontSize',fs(8.3));
drawnow; saveFigure(f,fullfile(D.outputDir,'FigD3_RMS'));

% FigD4: fixed-gain sensitivity to the test transition probability, w=0.
% A separate footer keeps the legend clear of the curves and x label.
f=paperCanvas('Scheduling sensitivity',4.65,3.35);
a=newAxis(f,[.16 .30 .81 .64]);
sensitivityPanel(a,D.schedule,'',col);
horizontalKey(f,col);
drawnow; saveFigure(f,fullfile(D.outputDir,'FigD4_Scheduling'));
end

function horizontalKey(f,col)
% Fixed, centered footer. Positions are normalized within the footer axes.
a=axes('Parent',f,'Units','normalized','Position',[.14 .035 .82 .105],...
    'XLim',[0 1],'YLim',[0 1],'Visible','off');
hold(a,'on');
font='Times New Roman';
if exist('OCTAVE_VERSION','builtin'), font='Liberation Serif'; end
x=[.015 .335 .665]; y=.5; len=.065;
curve(a,[x(1) x(1)+len],[y y],col(1,:),'-');
referenceMarkers(a,x(2)+len/2,y,col(1,:));
curve(a,[x(3) x(3)+len],[y y],col(2,:),'--');
names={'Learned','Markov design','i.i.d. design'};
for k=1:3
    text(a,x(k)+len+.015,y,names{k},'FontName',font,'FontSize',fs(8.0),...
        'Color',[.1 .1 .1],'VerticalAlignment','middle','HorizontalAlignment','left',...
        'Clipping','off');
end
end

function f=paperCanvas(name,w,h)
f=figure('Name',name,'NumberTitle','off','Color','w','Units','inches',...
    'Position',[.3 .5 w*1.35 h*1.35],'PaperUnits','inches','PaperSize',[w h],...
    'PaperPosition',[0 0 w h],'PaperPositionMode','manual','InvertHardcopy','off');
end

function responsePanel(ax,p,Y,ylab,col,margin)
% Formation panels deliberately contain no shading or duration labels.
set(ax,'XLim',[0 p.t(end)],'YLim',includeZero(Y,margin));
curve(ax,p.t,Y(:,1),col(1,:),'-');
curve(ax,p.t,Y(:,2),col(2,:),'--');
ylabel(ax,ylab,'FontSize',fs(8.7));
end

function shadeHold(ax,p)
s=p.longest; xx=[s.t0 s.t1]; yy=ylim(ax); yy=yy(:).';
patch('Parent',ax,'XData',xx([1 2 2 1]).','YData',yy([1 1 2 2]).',...
    'FaceColor',[.915 .935 .95],'EdgeColor','none');
end

function labelHold(ax,p)
% Annotate only the command panel. The duration is computed from the path.
s=p.longest; yr=ylim(ax); y=yr(1)+.72*diff(yr);
x=(s.t0+s.t1)/2;
plot(ax,[s.t0 s.t0 s.t1 s.t1],...
    [y-.045*diff(yr) y y y-.045*diff(yr)],...
    'LineWidth',.8,'Color',[.36 .39 .43]);
text(ax,x,y+.035*diff(yr),sprintf('%.3g s',s.t1-s.t0),...
    'HorizontalAlignment','center','VerticalAlignment','bottom',...
    'FontSize',fs(8.2),'Color',[.2 .22 .24],'FontName',get(ax,'FontName'));
end

function scheduleStrip(f,pos,p,col)
ax=newAxis(f,pos);
t=p.t;
set(ax,'XLim',[0 t(end)],'YLim',[.42 2.58],'XTick',0:2:t(end), ...
    'YTick',[],'TickLength',[.006 .006]);
starts=[1;find(diff(p.theta)~=0)+1];
after=[starts(2:end);numel(p.theta)+1];
for j=1:numel(starts)
    i=p.theta(starts(j)); xx=[t(starts(j)),t(after(j))];
    if exist('OCTAVE_VERSION','builtin')
        plot(ax,xx,[3-i 3-i],'-','Color',col(i,:),'LineWidth',7.0);
    else
        yy=(3-i)+[-.30 .30];
        patch('Parent',ax,'XData',xx([1 2 2 1]).','YData',yy([1 1 2 2]).',...
            'FaceColor',col(i,:),'EdgeColor','none');
    end
end
for i=1:2
    text(ax,-.012*t(end)/pos(3),3-i,sprintf('Act. %d',i), ...
        'HorizontalAlignment','right','VerticalAlignment','middle','FontSize',fs(8),...
        'Color',col(i,:),'FontName',get(ax,'FontName'),'Clipping','off');
end
xlabel(ax,'Time (s)','FontSize',fs(8.7));
end

function h=sensitivityPanel(ax,b,cap,col)
x=b.q; ys=b.rho; v=b.nominalQ; nx=numel(x);
yr=[min(.80,min(ys(:))-.018) max(1.115,max(ys(:))+.04)];
yr=round(yr*1000)/1000;
xr=[x(1) x(end)]; gray=[.38 .40 .42];
set(ax,'XLim',xr,'YLim',yr,'XTick',unique([.5:.1:.9 round(v*1e4)/1e4]));
if yr(1)>=.79 && yr(2)<1.14, set(ax,'YTick',.8:.1:1.10); end
plot(ax,xr,[1 1],'-','Color',gray,'LineWidth',.84);
plot(ax,[v v],[yr(1) max(b.nominal)+.025*diff(yr)],':','Color',gray,'LineWidth',.94);
h=cell(1,3);
h{1}=curve(ax,x,ys(:,1),col(1,:),'-');
h{3}=curve(ax,x,ys(:,3),col(2,:),'--');
% Draw a subset of the reference points, including the nominal test.
ii=unique([round(linspace(5,nx-4,9)) find(x==v,1)]);
ii=ii(abs(x(ii)-v)>=.016 | x(ii)==v);
h{2}=referenceMarkers(ax,x(ii),ys(ii,2),col(1,:));
ms=4.3; if exist('OCTAVE_VERSION','builtin'),ms=2.2;end
plot(ax,v,b.nominal(3),'s','Color',col(2,:),'MarkerSize',ms,'MarkerFaceColor',col(2,:));
if ~isempty(cap), title(ax,cap,'FontWeight','normal','FontSize',fs(9.5)); end
xlabel(ax,'Self-transition probability','FontSize',fs(8.7));
ylabel(ax,'Spectral radius','FontSize',fs(8.7));
end

function h=referenceMarkers(ax,x,y,col)
ms=4.2; lw=.85;
if exist('OCTAVE_VERSION','builtin'), ms=2.2; lw=1.6; end
h=plot(ax,x,y,'LineStyle','none','Marker','o','Color',col,...
    'MarkerSize',ms,'MarkerFaceColor','w','LineWidth',lw);
end

function r=includeZero(x,margin)
a=min([0;x(:)]); b=max([0;x(:)]); d=b-a; if d==0, d=1; end
r=[a-margin*d,b+margin*d];
end

function ax=newAxis(f,pos)
font='Times New Roman';
tick=.012;
if exist('OCTAVE_VERSION','builtin'), font='Liberation Serif'; tick=.006; end
ax=axes('Parent',f,'Units','normalized','Position',pos,'Color','w',...
    'XScale','linear','YScale','linear','XGrid','off','YGrid','off',...
    'XMinorGrid','off','YMinorGrid','off','TickDir','out','Box','off',...
    'FontName',font,'FontSize',fs(8.3),'LineWidth',.72,...
    'XColor',[.1 .1 .1],'YColor',[.1 .1 .1],'TickLength',[tick tick]);
hold(ax,'on');
if ~exist('OCTAVE_VERSION','builtin') && isprop(ax,'Toolbar') && ~isempty(ax.Toolbar), ax.Toolbar.Visible='off'; end
end

function z=fs(pt)
z=pt;
if exist('OCTAVE_VERSION','builtin') && strcmpi(graphics_toolkit(),'gnuplot'), z=pt*1.41; end
end

function labels(ax,name,x,y)
title(ax,name,'FontWeight','normal','FontSize',fs(9.5));
if ~isempty(x), xlabel(ax,x,'FontSize',fs(8.7)); end
ylabel(ax,y,'FontSize',fs(8.7));
end

function h=curve(ax,xx,yy,col,ls)
lw=1.22;
if exist('OCTAVE_VERSION','builtin'), lw=2.14; end
h=plot(ax,xx,yy,'LineStyle',ls,'Color',col,'LineWidth',lw);
end

function smallKey(ax,col,labels,x,y)
xr=xlim(ax); yr=ylim(ax); pos=get(ax,'Position'); ls={'-','--'};
for i=1:2
    y0=yr(1)+(y-(i-1)*.040/pos(4))*diff(yr);
    x0=xr(1)+x*diff(xr); dx=diff(xr)/pos(3);
    if strcmp(labels{1},'Actuator 1'), ls{2}='-'; end
    curve(ax,x0+[0 .046]*dx,[y0 y0],col(i,:),ls{i});
    text(ax,x0+.053*dx,y0,labels{i},'FontSize',fs(8.3),'FontName',get(ax,'FontName'),...
        'VerticalAlignment','middle','HorizontalAlignment','left','Color',[.1 .1 .1]);
end
end

function saveFigure(f,base)
if exist('OCTAVE_VERSION','builtin') && strcmpi(graphics_toolkit(f),'gnuplot')
    print(f,[base '.pdf'],'-dpdfcairo');
    print(f,[base '.eps'],'-depscairo','-loose');
    print(f,[base '.png'],'-dpngcairo');   % quick preview in Octave
else
    set(f,'Renderer','painters');
    print(f,[base '.pdf'],'-dpdf','-painters');
    print(f,[base '.eps'],'-depsc','-painters');
    print(f,[base '.png'],'-dpng','-r450');
end
end

function writeSection(D)
% Write quantitative statements for this run. Keep labels compatible with
% the manuscript. The model-based benchmark never enters the learned gains.
out=D.outputDir; c=D.config; h=D.path.longest; b=D.schedule;
z=D.cost.rows; m=D.moments;
i=2*h.held-1; a=abs(D.path.xi(h.k0+1,i)); y=abs(D.path.xi(h.kEnd+2,i));
f=openText(out,'SectionD_text.tex'); guard=onCleanup(@()fclose(f)); %#ok<NASGU>
emit(f,{'% Generated from the current D. Requires graphicx, amsmath and amssymb.',...
'% Place the four FigD*.pdf files and the .tex files in the manuscript directory.',...
'\subsection{Closed-Loop Performance}',...
'\label{subsec:agv_closed_loop}',...
'\input{FigureD}',...
['The policies obtained at $j=' num2str(D.jstop) '$ are applied from $\xi_0=\xi_{\mathrm r}$'],...
'with fixed gains and no exploration or state resets.',...
['Figs.~\ref{fig:agv_formation} and~\ref{fig:agv_actuation} show the response. In the latter, actuator~' num2str(h.active) ' receives'],...
[num2str(h.length) ' consecutive updates over $[' num2str(h.t0,'%.6g') ',' num2str(h.t1,'%.6g') ')$~s.'],...
['Actuator~' num2str(h.held) ' retains its command of $' num2str(h.value,'%.3g') '~\mathrm{m/s^2}$'],...
['as $|e_' num2str(h.held) '|$ changes from $' num2str(a,'%.3g') '$ to $' num2str(y,'%.3g') '$~m.'],...
'',...
'Fig.~\ref{fig:agv_rms} reports the root-mean-square norm of the spacing errors,',...
'computed from the coupled second-moment recursion.',...
['At $' num2str(m.t(end)) '$~s, the values for initial modes~1 and~2 are $' num2str(1000*m.rmsSpacing(end,1),'%.3g') '$ and $' num2str(1000*m.rmsSpacing(end,2),'%.3g') '$~mm, respectively.'],...
['The second-moment operator for the full augmented state has spectral radius $' num2str(D.pair.rho,'%.4f') '$ under the learned policy pair,'],...
'confirming mean-square stability at termination.',...
'',...
'Fig.~\ref{fig:agv_scheduling} isolates the effect of temporal correlation by varying $p_{11}=p_{22}$',...
'while preserving equal stationary access probabilities. The control gains remain fixed and $w=0$.',...
['The two model-based designs use Theorem~\ref{theorem1} with self-transition probabilities $' num2str(b.nominalQ,'%.5g') '$ (Markov) and $0.5$ (i.i.d.).'],...
'Both use the current scheduling mode.',...
'',...
'\input{TableD}',...
['For the i.i.d.\ design, the spectral radius changes from $' num2str(b.iidTest(3),'%.4f') '$ under independent access to $' num2str(b.nominal(3),'%.4f') '$ under the nominal SCP.'],...
['The corresponding nominal values are $' num2str(b.nominal(1),'%.5f') '$ for the learned controller and $' num2str(b.nominal(2),'%.5f') '$ for the Markov design.']});
if b.nominal(3)>1 && b.iidTest(3)<1 && b.nominal(1)<1
    emit(f,{'Thus, equal long-run access rates alone do not ensure mean-square stability in this example.'});
end
if b.nominalQ<.90 && b.rho(b.q==.90,1)>1
    emit(f,{['At $p_{11}=p_{22}=0.9$, the learned controller also loses mean-square stability (spectral radius $' num2str(b.rho(b.q==.90,1),'%.4f') '$).']});
end
emit(f,{'',...
'Table~\ref{tab:agv_cost} compares the learned and Nash control policies under the nominal SCP.',...
'Both use $w_k=K_{2,\theta_k}^*\xi_k$ evaluated along their respective trajectories.',...
'Let $\widetilde P_{1,i}$ denote the cost matrix obtained offline from the coupled Lyapunov equations for the learned controller under this disturbance policy.',...
'The maximum relative cost increase over all nonzero initial augmented states is the largest generalized eigenvalue of',...
'$(\widetilde P_{1,i}-P_{1,i}^*,P_{1,i}^*)$.',...
['Across both modes, this increase is at most $' num2str(ceil(max(z(:,5))*1e5)/1e5,'%.5f') '\%$.']});
end
