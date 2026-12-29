function R = AGV_TemporalCorrelation(grid,seed,outDir,makePlot,gamma,tol)
% AGV_TEMPORALCORRELATION  Paired synchronous Q-learning experiment.
% R = AGV_TemporalCorrelation();                       % full paper sweep
% R = AGV_TemporalCorrelation([.50 .78 .79 .80 .81]); % quick check
% R = AGV_TemporalCorrelation([],42,'run42',false);   % headless
% R = AGV_TemporalCorrelation('replot',[],'run42');   % reload saved results
% Optional arguments 5 and 6 override gamma and the gain tolerance.
% R = AGV_TemporalCorrelation([.5 .78 .79 .8 .81],2026,'audit',false,13,1e-6);
% MATLAB or GNU Octave. No Control System or Optimization Toolbox needed.
% Column 1 uses the true transition weights. Column 2 uses 1/2 in the
% targets only. Both learn anew on the same actual scheduling law.
% The separate equal-budget check extends the faster nominal run to the
% slower stopping iteration. It never replaces points in the main figure.
% No gain is reported if the learning checks or the stopping test fail.
if nargin<3 || isempty(outDir), outDir=fullfile(pwd,'AGV_TemporalCorrelation_results'); end
if nargin>=1 && ischar(grid) && strcmpi(grid,'replot')
    s=load(fullfile(outDir,'TemporalCorrelation.mat'),'R');
    R=s.R; drawFigure(R,outDir); return
end
if nargin<1 || isempty(grid), grid=(50:90)/100; end
if nargin<2 || isempty(seed), seed=42; end
if nargin<4 || isempty(makePlot), makePlot=true; end
if nargin<5 || isempty(gamma), gamma=13; end
if nargin<6 || isempty(tol), tol=1e-4; end
assert(isscalar(tol) && isfinite(tol) && tol>0,'Invalid tolerance.');
assert(isnumeric(grid) && isreal(grid) && isvector(grid) && all(grid>=.5 & grid<1) && ...
       all(diff(grid)>0),'Use increasing probabilities in [0.5,1).');
assert(isscalar(seed) && isfinite(seed) && seed==fix(seed) && seed>=0 && seed<2^32,'Invalid seed.');
assert(isscalar(gamma) && isfinite(gamma) && gamma>0,'Invalid gamma.');
old=rng; restore=onCleanup(@() rng(old)); %#ok<NASGU>
if ~exist(outDir,'dir'), mkdir(outDir); end
c.T=.1; c.Q=diag([4 1 4 1 .1 .1]); c.gamma=gamma; c.beta=60;
c.reset=[.5;0;-.3;0;0;0]; c.firstMode=1; c.L=120; c.Ts=24;
c.sigma1=.4; c.Sigma2=.09*eye(3); c.tol=tol; c.consecutive=5;
c.minUpdates=0; c.maxIter=1600; c.maxCond=1e8; c.maxResidual=1e-9; c.seed=seed;
c.engine=version;
if exist('OCTAVE_VERSION','builtin'), c.engine=['GNU Octave ' version]; end
% Model used by the simulator and the independent post-training test only.
T=c.T; g=[T^2/2;T]; A=kron(eye(2),[1 T;0 1]);
B=kron([-1 0;1 -1],g); G=kron([1 -1 0;0 1 -1],g);
plant=@(x,i,u,w) sampleAGV(x,i,u,w,A,B,G);
R.config=c; R.grid=grid(:); n=numel(grid); R.methods={'Markov','iid'};
R.rho=nan(n,2); R.steps=nan(n,2); R.converged=false(n,2);
fprintf('\nAGV | %s | gamma = %g, seed = %d | evaluation w = 0\n',c.engine,gamma,seed);
fprintf('     p     rho(Markov)    rho(iid)       attempted updates    status\n');
for m=1:n
    eta=grid(m); actual=[eta 1-eta;1-eta eta];
    for method=1:2
        target=actual;
        if method==2, target=.5*ones(2); end
        % Reset both RNGs, not the operating schedule within a run.
        rng(seed,'twister');
        S=learn(plant,c,actual,target);
        S.actual=actual; S.target=target; S.rho=NaN;
        if S.ok, S.rho=spectralRadius(A,B,actual,S.K1); end
        R.run(m,method)=S;
        R.rho(m,method)=S.rho; R.steps(m,method)=S.attempt;
        R.converged(m,method)=S.ok;
    end
    u=R.run(m,1); v=R.run(m,2); h=min(u.attempt,v.attempt);
    assert(isequal(u.samples(1:h),v.samples(1:h)) && ...
           isequal(u.nextMode(1:h),v.nextMode(1:h)),'Pairing check failed.');
    if eta==.5 && u.ok && v.ok
        assert(isequal(u.K1,v.K1) && isequal(u.K2,v.K2),'i.i.d. identity check failed.');
    end
    fprintf(' %6.3f    %11.8f   %11.8f     %4d / %4d         %s / %s\n',...
            eta,u.rho,v.rho,u.attempt,v.attempt,u.status,v.status);
end
R.stable=nan(n,2); R.stable(R.converged)=double(R.rho(R.converged)<1);
R.equalBudget=equalBudgetCheck(R,plant,A,B);
save(fullfile(outDir,'TemporalCorrelation.mat'),'R','-v7');
exportResults(R,outDir);
fprintf('\nCompleted runs: Markov %d/%d, i.i.d. %d/%d. NaN = no accepted controller.\n',...
        sum(R.converged(:,1)),n,sum(R.converged(:,2)),n);
if makePlot, drawFigure(R,outDir); end
fprintf('Results in %s\n',outDir);
end

function test=equalBudgetCheck(R,plant,A,B)
% Check whether earlier termination explains the nominal stability gap.
% Replay the shorter run through the later stopping time, keeping its
% original seed and data-generation mechanism. Neither run is warm-started.
test=struct('available',false,'message','Nominal pair unavailable');
m=find(abs(R.grid-.8)<1e-10,1);
if isempty(m) || ~all(R.converged(m,:)), return; end
c=R.config; pair=R.run(m,:); budget=max(R.steps(m,:));
c.minUpdates=budget; c.maxIter=budget;
test.budget=budget;
for k=1:2
    if pair(k).completed==budget, continue; end
    actual=pair(k).actual; target=pair(k).target;
    rng(c.seed,'twister');
    S=learn(plant,c,actual,target);
    if ~S.ok
        test.message=['Extension ended at update ' num2str(S.attempt) ' (' S.status ')'];
        test.partial=S; fprintf('Equal-budget check: %s\n',test.message); return
    end
    S.actual=actual; S.target=target; S.rho=spectralRadius(A,B,actual,S.K1);
    pair(k)=S;
end
assert(isequal(pair(1).samples,pair(2).samples) && isequal(pair(1).nextMode,pair(2).nextMode),...
    'Equal-budget check did not use the same scheduling stream.');
test.available=true; test.message='ok'; test.run=pair; test.rho=[pair.rho];
test.transitions=sum(pair(1).samples); test.retained=2*c.L*budget;
fprintf('Nominal equal-budget check: %d updates, %d transitions per method, radii %.9f / %.9f.\n',...
        budget,test.transitions,test.rho);
end

function xn=sampleAGV(xi,i,u,w,A,B,G)
mu=xi(5:6); mu(i)=u;
xn=[A*xi(1:4)+B*mu+G*w;mu];
end

function S=learn(plant,c,actual,target)
% Fresh zero gains and identical initial critic kernels for every run.
H=zeros(10,10,2,2);
for i=1:2
    H(:,:,1,i)=blkdiag(c.beta*c.Q,1,zeros(3));
    H(:,:,2,i)=blkdiag(-c.beta*c.Q,-1,c.gamma^2*eye(3));
end
K1=zeros(1,6,2); K2=zeros(3,6,2);
mask=tril(true(10)); [a,b]=find(mask);
theta=c.firstMode; streak=0; N=c.maxIter; steps=zeros(N,1); last=steps;
delta=nan(N,1); rankRaw=nan(N,2); kappa=rankRaw; res=rankRaw;
m1=rankRaw; m2=rankRaw; status='iterationLimit'; mode=0;
for j=1:N
    [Z,Xn,theta,steps(j)]=collect(plant,c,actual,K1,K2,theta);
    last(j)=theta; Hnew=zeros(size(H));
    for i=1:2
        z=Z(:,:,i); xn=Xn(:,:,i); Phi=z(:,a).*z(:,b);
        q=sum((z(:,1:6)*c.Q).*z(:,1:6),2)+z(:,7).^2;
        Y=[q,-q+c.gamma^2*sum(z(:,8:10).^2,2)];
        % Both critics use old policies, unperturbed successor actions and
        % the same measured successor for both possible next modes.
        for s=1:2
            V=[xn,xn*K1(:,:,s).',xn*K2(:,:,s).'];
            for p=1:2
                Y(:,p)=Y(:,p)+target(i,s)*sum((V*H(:,:,p,s)).*V,2);
            end
        end
        if any(~isfinite(Phi(:))) || any(~isfinite(Y(:)))
            status='nonfiniteData'; mode=i; break
        end
        sv=svd(Phi,0); rankRaw(j,i)=sum(sv>max(size(Phi))*eps(sv(1)));
        scale=sqrt(sum(Phi.^2,1));
        if rankRaw(j,i)~=55 || any(scale<=0) || any(~isfinite(scale))
            status='rankLoss'; mode=i; break
        end
        D=bsxfun(@rdivide,Phi,scale); sv=svd(D,0);
        kappa(j,i)=sv(1)/sv(end);
        if kappa(j,i)>c.maxCond || sum(sv>max(size(D))*eps(sv(1)))~=55
            status='conditioning'; mode=i; break
        end
        % Column scaling changes coordinates, not the LS objective.
        coeff=bsxfun(@rdivide,D\Y,scale.');
        res(j,i)=norm(Phi*coeff-Y,'fro')/max(1,norm(Y,'fro'));
        if ~isfinite(res(j,i)) || res(j,i)>c.maxResidual
            status='residual'; mode=i; break
        end
        for p=1:2
            W=zeros(10); W(mask)=coeff(:,p);
            Hnew(:,:,p,i)=(W+W.')/2;
        end
        m1(j,i)=Hnew(7,7,1,i); m2(j,i)=min(eig(Hnew(8:10,8:10,2,i)));
    end
    if mode~=0, break; end
    bad=find(m1(j,:)<=0 | m2(j,:)<=0,1);
    if ~isempty(bad)
        mode=bad;
        if m1(j,mode)<=0, status='Huu'; else, status='Hww'; end
        break
    end
    % All modes are improved synchronously. Disturbance best response first.
    U=zeros(size(K1)); Wgain=zeros(size(K2)); delta(j)=0;
    for i=1:2
        H1=Hnew(:,:,1,i); H2=Hnew(:,:,2,i);
        Wgain(:,:,i)=-(H2(8:10,8:10)\(H2(8:10,1:6)+H2(8:10,7)*K1(:,:,i)));
        U(:,:,i)=-(H1(7,1:6)+H1(7,8:10)*Wgain(:,:,i))/H1(7,7);
        delta(j)=max([delta(j),norm(U(:,:,i)-K1(:,:,i),'fro'),...
                           norm(Wgain(:,:,i)-K2(:,:,i),'fro')]);
    end
    K1=U; K2=Wgain; H=Hnew;
    if delta(j)<c.tol, streak=streak+1; else, streak=0; end
    if streak>=c.consecutive && j>=c.minUpdates, status='ok'; break; end
end
S.ok=strcmp(status,'ok'); S.status=status; S.failedMode=mode; S.attempt=j;
S.completed=j-(mode~=0); S.K1=nan(size(K1)); S.K2=nan(size(K2));
if S.ok, S.K1=K1; S.K2=K2; end
S.delta=delta(1:j); S.samples=steps(1:j); S.nextMode=last(1:j);
S.rankRaw=rankRaw(1:j,:); S.condScaled=kappa(1:j,:); S.residual=res(1:j,:);
S.Huu=m1(1:j,:); S.minEigHww=m2(1:j,:);
end

function [Z,Xn,theta,k]=collect(plant,c,actual,K1,K2,theta)
% Save the first L transitions for each mode, including the last in a
% rollout before reset. Full buffers never block physical transitions.
Z=zeros(c.L,10,2); Xn=zeros(c.L,6,2);
cnt=[0 0]; k=0; C=chol(c.Sigma2,'lower');
while any(cnt<c.L)
    xi=c.reset; noise=randn(4,c.Ts); draws=rand(1,c.Ts);
    for h=1:c.Ts
        i=theta;
        u=K1(:,:,i)*xi+c.sigma1*noise(1,h);
        w=K2(:,:,i)*xi+C*noise(2:4,h);
        next=plant(xi,i,u,w);
        if cnt(i)<c.L
            cnt(i)=cnt(i)+1;
            Z(cnt(i),:,i)=[xi;u;w].'; Xn(cnt(i),:,i)=next.';
        end
        k=k+1; xi=next; theta=1+(draws(h)>=actual(i,1));
        if all(cnt==c.L), break; end
    end
end
end

function r=spectralRadius(A,B,actual,K1)
% Full augmented state, w=0. No training noise and no resets.
I=eye(2); F=zeros(6,6,2);
for i=1:2
    e=I(:,i); Z=I-e*e.';
    F(:,:,i)=[A B*Z;zeros(2,4) Z]+[B*e;e]*K1(:,:,i);
end
L=kron(actual.',eye(36))*blkdiag(kron(F(:,:,1),F(:,:,1)),kron(F(:,:,2),F(:,:,2)));
r=max(abs(eig(L)));
end

function exportResults(R,outDir)
b=fopen(fullfile(outDir,'nominal_equal_budget.csv'),'w'); assert(b>=0,'Cannot open budget CSV');
closeBudget=onCleanup(@() fclose(b)); %#ok<NASGU>
fprintf(b,'status,updates,generated_per_method,retained_per_method,rho_markov,rho_iid\n');
v=R.equalBudget;
if v.available
    fprintf(b,'ok,%d,%d,%d,%.15g,%.15g\n',v.budget,v.transitions,v.retained,v.rho);
else
    fprintf(b,'%s,NaN,NaN,NaN,NaN,NaN\n',v.message);
end
f=fopen(fullfile(outDir,'comparison.csv'),'w'); assert(f>=0,'Cannot open comparison.csv');
closeFile=onCleanup(@() fclose(f)); %#ok<NASGU>
fprintf(f,'p_actual,rho_markov,rho_iid,stable_markov,stable_iid,status_markov,status_iid\n');
for m=1:numel(R.grid)
    fprintf(f,'%.15g,%.15g,%.15g,%g,%g,%s,%s\n',R.grid(m),R.rho(m,:),R.stable(m,:),...
        R.run(m,1).status,R.run(m,2).status);
end
d=fopen(fullfile(outDir,'diagnostics.csv'),'w'); assert(d>=0,'Cannot open diagnostics.csv');
closeDiag=onCleanup(@() fclose(d)); %#ok<NASGU>
fprintf(d,['p_actual,method,p_target,status,attempt,completed_updates,failed_mode,' ...
           'transitions,min_rank,max_cond_scaled,max_residual,min_Huu,min_eig_Hww,last_completed_change\n']);
for m=1:numel(R.grid)
    for k=1:2
        s=R.run(m,k); endChange=NaN;
        if s.completed>0, endChange=s.delta(s.completed); end
        fprintf(d,'%.15g,%s,%.15g,%s,%d,%d,%d,%d,%g,%.12g,%.12g,%.12g,%.12g,%.12g\n',...
            R.grid(m),R.methods{k},s.target(1,1),s.status,s.attempt,s.completed,s.failedMode,...
            sum(s.samples),min(s.rankRaw(:)),max(s.condScaled(:)),max(s.residual(:)),...
            min(s.Huu(:)),min(s.minEigHww(:)),endChange);
    end
end
end

function drawFigure(R,outDir)
% One-column, white, linear axes. NaNs break the curve at failed runs.
x=R.grid; y=R.rho; blue=[.040 .298 .475]; red=[.745 .276 .043];
isOct=exist('OCTAVE_VERSION','builtin')~=0;
if isOct && any(strcmp(available_graphics_toolkits(),'gnuplot'))
    graphics_toolkit('gnuplot');
end
gnu=isOct && strcmpi(graphics_toolkit(),'gnuplot');
font='Times New Roman'; fscale=1; lw=1.15; thin=.64; mk=4.8; tick=.013;
if gnu
    font='Liberation Serif'; fscale=1.40; lw=2.3; thin=1.10; mk=2.55; tick=.007;
end
w=3.65; h=2.48;
f=figure('Name','Impact of temporal correlation','NumberTitle','off',...
    'Color','w','Units','inches','Position',[.4 .6 1.65*w 1.65*h],...
    'PaperUnits','inches','PaperSize',[w h],'PaperPosition',[0 0 w h],...
    'PaperPositionMode','manual','InvertHardcopy','off');
a=axes('Parent',f,'Units','normalized','Position',[.165 .292 .79 .663],...
    'XScale','linear','YScale','linear','Color','w','XGrid','off','YGrid','off',...
    'FontName',font,'FontSize',8.4*fscale,'TickDir','out','Box','off',...
    'XColor',[.1 .1 .1],'YColor',[.1 .1 .1],'TickLength',[tick tick],'LineWidth',thin);
hold(a,'on');
if ~isOct && isprop(a,'Toolbar') && ~isempty(a.Toolbar), a.Toolbar.Visible='off'; end
v=y(isfinite(y)); v=[v;1]; xr=[min(x),max(x)]; yr=[min(v),max(v)];
if diff(xr)==0, xr=xr+[-.05 .05]; end
if diff(yr)<.03, yr=yr+[-.03 .03]; end
yr=yr+[-.09 .10]*diff(yr);
paperRange=abs(xr(1)-.5)<1e-10 && abs(xr(2)-.9)<1e-10 && ...
    min(v)>.80 && max(v)<1.09;
if paperRange
    yr=[.80 1.09]; set(a,'XTick',.5:.1:.9,'YTick',.8:.05:1.05,...
        'XTickLabel',{'0.5','0.6','0.7','0.8','0.9'},...
        'YTickLabel',{'0.80','0.85','0.90','0.95','1.00','1.05'});
end
set(a,'XLim',xr,'YLim',yr);
plot(a,xr,[1 1],'-','Color',[.39 .39 .39],'LineWidth',thin);
nom=find(abs(x-.8)<1e-10,1);
if ~isempty(nom) && .8>xr(1) && .8<xr(2)
    plot(a,[.8 .8],yr,':','Color',[.53 .53 .53],'LineWidth',thin);
end
colors=[blue;red]; styles={'-','--'}; markers={'o','s'};
for k=1:2
    % Do not connect widely spaced points in a diagnostic subset.
    if numel(x)>12 || (numel(x)>1 && max(diff(x))<1.6*min(diff(x)))
        plot(a,x,y(:,k),'LineStyle',styles{k},'Color',colors(k,:),'LineWidth',lw);
    end
    isolated=isfinite(y(:,k)) & ~[false;isfinite(y(1:end-1,k))] & ~[isfinite(y(2:end,k));false];
    if ~isempty(nom), isolated(nom)=isfinite(y(nom,k)); end
    if numel(x)<=12, isolated=isfinite(y(:,k)); end
    if any(isolated)
        plot(a,x(isolated),y(isolated,k),'LineStyle','none','Marker',markers{k},...
          'MarkerFaceColor','w','MarkerEdgeColor',colors(k,:),'LineWidth',lw*.83,...
          'MarkerSize',mk,'Clipping','off');
    end
end
if paperRange && ~isempty(nom) && all(isfinite(y(nom,:))) && y(nom,2)>1 && y(nom,1)<.97
    text(a,.788,y(nom,2)+.025,sprintf('%.4f',y(nom,2)),'HorizontalAlignment','right',...
        'FontSize',8.2*fscale,'FontName',font,'Color',red,'VerticalAlignment','middle');
    text(a,.812,y(nom,1)-.017,sprintf('%.4f',y(nom,1)),'HorizontalAlignment','left',...
        'FontSize',8.2*fscale,'FontName',font,'Color',blue,'VerticalAlignment','middle');
end
xlabel(a,'Self-transition probability','FontSize',8.7*fscale,'FontName',font);
ylabel(a,'Spectral radius','FontSize',8.7*fscale,'FontName',font);
% A dedicated footer keeps the legend centered in both graphics systems.
key=axes('Parent',f,'Units','normalized','Position',[0 .006 1 .105],...
    'XLim',[0 1],'YLim',[0 1],'Visible','off','Color','none');
hold(key,'on'); keys={'Markov weights','i.i.d. weights'}; left=[.18 .56];
for k=1:2
    if numel(x)<=12 && (numel(x)==1 || max(diff(x))>=1.6*min(diff(x)))
        plot(key,left(k)+.055,.5,'LineStyle','none','Marker',markers{k},...
          'MarkerFaceColor','w','MarkerEdgeColor',colors(k,:),'LineWidth',lw*.83,'MarkerSize',mk);
    else
        plot(key,left(k)+[0 .08],[.5 .5],'LineStyle',styles{k},'Color',colors(k,:),'LineWidth',lw);
    end
    text(key,left(k)+.099,.50,keys{k},'FontSize',8.4*fscale,'FontName',font,...
        'VerticalAlignment','middle','HorizontalAlignment','left','Color',[.08 .08 .08]);
end
drawnow;
base=fullfile(outDir,'TemporalCorrelation');
if gnu
    print(f,[base '.pdf'],'-dpdfcairo');
    print(f,[base '.eps'],'-depscairo','-loose');
    print(f,[base '.png'],'-dpngcairo');
else
    set(f,'Renderer','painters');
    print(f,[base '.pdf'],'-dpdf','-painters');
    print(f,[base '.eps'],'-depsc','-painters');
    print(f,[base '.png'],'-dpng','-r600');
end
end
