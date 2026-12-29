function R = AGV_Attenuation_v3(source)
% AGV_ATTENUATION_V3   Equal-energy disturbance tests for the AGV formation.
%   R = AGV_Attenuation_v3;    % archived Section C gains at j = 105
%   R = AGV_Attenuation_v3(D); % D returned by AGV_SectionD_v4
%   R = AGV_Attenuation_v3('path/to/SectionD.mat');
% Standalone MATLAB/Octave. The model is used only for offline evaluation.
% The controller uses theta_k and the learned control gain. Each applied
% disturbance replaces the learned disturbance law. No exploration or resets.
% R.peak, R.peakTime, R.J1 and R.ratio have dimensions [3,2,2]:
%   vehicle (leader, follower 1, follower 2), initial mode, scenario.
% R.rms also has a leading time dimension. R.pulse(:,s) starts at k = 0.
% The second-moment recursion is deterministic. No Monte Carlo seed is needed.
% R.costChangePct(q,i) compares the expected costs at the same energy.
% R.tableTeX is the complete, printable LaTeX table (booktabs + multirow).
% The console also reports the separate storage check.
if nargin==0 || isempty(source)
    T=0.1; Pi=[.8 .2;.2 .8]; Q=diag([4 1 4 1 .1 .1]); gamma=13; j=105;
    K=[0.39839433016747677 0.91734768583148074 -0.11615215535421491 -0.13804605390549507 -2.8700753865778261e-16 0.034503171085803676;
       0.24129523179243062 0.6883598364480854 0.62336180517855955 1.1602007469783107 0.14245641433685138 -2.8579533882216679e-14];
else
    if ~isstruct(source), a=load(char(source),'D'); source=a.D; end
    c=source.config; T=c.T; Pi=c.Pi; Q=c.Q; gamma=c.gamma;
    K=reshape(source.K1,6,2).'; j=source.jstop;
end
assert(T>0 && abs(round(1/T)*T-1)<1e-10,'The pulse must align with the sample grid.');
assert(isequal(size(Pi),[2,2]) && isequal(size(Q),[6,6]) && isequal(size(K),[2,6]));
assert(all(Pi(:)>=0) && norm(sum(Pi,2)-1,inf)<1e-12 && min(eig(Q))>0);
g=[T^2/2;T]; A=kron(eye(2),[1 T;0 1]); B=kron([-1 0;1 -1],g);
G=[kron([1 -1 0;0 1 -1],g);zeros(2,3)];
F=zeros(6,6,2); S=F; I=eye(2);
for i=1:2
    b=I(:,i); H=I-b*b.';
    F(:,:,i)=[A B*H;zeros(2,4) H]+[B*b;b]*K(i,:);
    S(:,:,i)=Q+K(i,:).'*K(i,:);
end
% Tail cost under the learned controller, once the two pulses have ended.
L=kron(Pi.',eye(36))*blkdiag(kron(F(:,:,1),F(:,:,1)),kron(F(:,:,2),F(:,:,2)));
rho=max(abs(eig(L)));
assert(rho<1,'The infinite tail calculation requires mean-square stability.');
P=reshape((eye(72)-L.')\S(:),6,6,2); P=(P+permute(P,[2 1 3]))/2;
for i=1:2
    V=Pi(i,1)*P(:,:,1)+Pi(i,2)*P(:,:,2);
    assert(norm(P(:,:,i)-S(:,:,i)-F(:,:,i).'*V*F(:,:,i),'fro')<1e-9);
end
% Each column is a two-pulse sequence. The first pulse spans [0,1).
% The second spans [1,2) in scenario I and [2,3) in scenario II.
n=round(1/T); N=30*n;
pulse=zeros(N,2); pulse(1:n,:)=-0.5;
pulse(n+1:2*n,1)=0.5; pulse(2*n+1:3*n,2)=0.5;
Ew=sum(pulse.^2,1);
assert(Ew(1)==Ew(2) && all(sum(pulse,1)==0),'Unexpected pulse energies or sums.');
names={'Leader','Follower 1','Follower 2'};
R=struct('T',T,'j',j,'gamma',gamma,'Pi',Pi,'K',K,'rho',rho,'energy',Ew);
R.pulse=pulse; R.gapSeconds=[0,1]; R.time=(0:N)'*T;
R.rms=zeros(N+1,3,2,2);
R.J1=zeros(3,2,2); R.peak=R.J1; R.peakTime=R.J1; R.ratio=R.J1;
R.tailError=R.J1;
for h=1:2
    last=find(pulse(:,h)~=0,1,'last');
    for q=1:3
        for init=1:2
            % M_i = E{[xi;1][xi;1]' 1(theta_k=i) | theta_0=init, xi_0=0}.
            % The appended one accounts for the nonzero deterministic input.
            M=zeros(7,7,2); M(7,7,init)=1; J=0; Jend=NaN;
            for k=0:N
                V=M(1:6,1:6,:);
                e2=sum(V(1,1,:)+V(3,3,:));
                R.rms(k+1,q,init,h)=sqrt(max(0,e2));
                % Evaluate the entire remaining response at pulse cessation.
                if k==last, Jend=J+P(:).'*V(:); end
                if k==N, break; end
                J=J+S(:).'*V(:);
                next=zeros(7,7,2);
                for i=1:2
                    U=[F(:,:,i) G(:,q)*pulse(k+1,h);zeros(1,6) 1];
                    C=U*M(:,:,i)*U.';
                    for s=1:2
                        next(:,:,s)=next(:,:,s)+Pi(i,s)*C;
                    end
                end
                M=next;
            end
            % Check the same infinite-horizon cost using the tail at 30 s.
            Jall=J+P(:).'*V(:);
            err=abs(Jall-Jend)/max(1,Jall);
            assert(err<1e-9 && Jall>=0,'Tail check failed.');
            R.tailError(q,init,h)=err;
            R.J1(q,init,h)=Jall;
            R.ratio(q,init,h)=sqrt(Jall/Ew(h));
            [R.peak(q,init,h),idx]=max(R.rms(:,q,init,h));
            R.peakTime(q,init,h)=(idx-1)*T;
        end
    end
end
fprintf('j = %d, gamma = %g, rho(w=0) = %.8f\n',j,gamma,rho);
fprintf('Pulse energies = %.5g, %.5g. Max relative tail error = %.2g\n',Ew(1),Ew(2),max(R.tailError(:)));
% Compare responses at the same disturbance site and initial mode.
R.costChangePct=100*(R.J1(:,:,2)./R.J1(:,:,1)-1);
R.ratioChangePct=100*(R.ratio(:,:,2)./R.ratio(:,:,1)-1);
assert(max(max(abs(R.costChangePct-100*((R.ratio(:,:,2)./R.ratio(:,:,1)).^2-1))))<1e-8);
fprintf('Follower 1, initial mode 2: J1 = %.8f -> %.8f, change = %+.4f%%\n',...
    R.J1(2,2,1),R.J1(2,2,2),R.costChangePct(2,2));
fprintf('Paired increases in both measures: %d of 6\n',...
    nnz((R.peak(:,:,2)>R.peak(:,:,1)) & (R.ratio(:,:,2)>R.ratio(:,:,1))));
lines={
    '\begin{table}[!t]';
    '\centering';
    '\caption{Disturbance attenuation for equal-energy pulse pairs}';
    '\label{tab:agv_attenuation}';
    '\footnotesize';
    '\renewcommand{\arraystretch}{1.12}';
    '\setlength{\tabcolsep}{0pt}';
    '\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}';
    '\toprule';
    '\multirow{2}{*}[-2.5pt]{\shortstack[l]{Disturbed\\AGV}} &';
    '\multirow{2}{*}[-2.5pt]{\shortstack{Initial\\mode}} &';
    '\multicolumn{2}{c}{Peak RMS error (m)} &';
    '\multicolumn{2}{c}{Norm ratio}\\';
    '\cmidrule(lr){3-4}\cmidrule(lr){5-6}';
    '& & \makebox[.155\columnwidth]{No gap}';
    '  & \makebox[.155\columnwidth]{1-s gap}';
    '  & \makebox[.155\columnwidth]{No gap}';
    '  & \makebox[.155\columnwidth]{1-s gap}\\';
    '\midrule';
};
for q=1:3
    if q>1, lines{end+1,1}='\addlinespace[3.5pt]'; end
    lines{end+1,1}=['\multirow{2}{*}{' names{q} '}'];
    for init=1:2
        lines{end+1,1}=sprintf('  & %d & %.3f & %.3f & %.3f & %.3f%s',...
            init,R.peak(q,init,1),R.peak(q,init,2),R.ratio(q,init,1),R.ratio(q,init,2),'\\');
    end
end
lines=[lines; {
    '\bottomrule';
    '\end{tabular*}';
    '\end{table}';
}];
R.tableTeX=sprintf('%s\n',lines{:});
fprintf('%s',R.tableTeX);
[peakRatio,idx]=max(R.ratio(:)); [q,init,h]=ind2sub(size(R.ratio),idx);
fprintf('Maximum tested ratio %.7f at %s, initial mode %d, scenario %d.\n',peakRatio,names{q},init,h);
% Independent offline check for causal disturbances and exogenous scheduling.
% A feasible storage tuple verifies the dissipation inequality in both modes.
% This check is separate from the twelve pulse responses reported in the table.
R.storage=storageCheck(F,G,S,Pi,gamma);
if R.storage.verified
    fprintf('Storage inequality at gamma = %g: min eigenvalues %.5g, %.5g.\n',gamma,R.storage.margin);
else
    fprintf('Storage check inconclusive. The pulse responses alone do not certify a uniform bound.\n');
end
end

function out=storageCheck(F,G,S,Pi,gamma)
% Seek X_i via a strict Riccati recursion. Test the original inequalities
% directly, without using the convergence criterion as a certificate.
X=zeros(6,6,2); delta=0.01;
out=struct('verified',false,'margin',[NaN NaN],'X',[]);
for iter=1:5000
    Y=X;
    for i=1:2
        E=Pi(i,1)*X(:,:,1)+Pi(i,2)*X(:,:,2); A=F(:,:,i);
        M=(gamma^2-delta)*eye(3)-G.'*E*G;
        if any(~isfinite(M(:))) || min(eig((M+M.')/2))<=1e-10, return; end
        B=A.'*E*G;
        Z=S(:,:,i)+delta*eye(6)+A.'*E*A+B*(M\B.');
        Y(:,:,i)=(Z+Z.')/2;
    end
    err=norm(Y(:)-X(:),inf); X=Y;
    if err<1e-10, break; end
end
if any(~isfinite(X(:))), return; end
for i=1:2
    E=Pi(i,1)*X(:,:,1)+Pi(i,2)*X(:,:,2); U=[F(:,:,i) G];
    V=blkdiag(X(:,:,i)-S(:,:,i),gamma^2*eye(3))-U.'*E*U;
    if min(eig(X(:,:,i)))<=1e-8, return; end
    out.margin(i)=min(eig((V+V.')/2));
end
out.X=X; out.verified=all(out.margin>1e-8);
end
