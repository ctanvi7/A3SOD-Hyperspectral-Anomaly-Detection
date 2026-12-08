function result = run_a3sod(matFile, outputDir, opts)
% A3SOD: RX, factorized low-rank residual, fixed and adaptive group sparsity.
% Ground truth is used for evaluation only.
if nargin < 1 || isempty(matFile)
    [name, folder] = uigetfile('*.mat','Select an ABU image');
    if isequal(name,0), error('No dataset selected'); end
    matFile = fullfile(folder,name);
end
if nargin < 2 || isempty(outputDir)
    [~,scene] = fileparts(matFile);
    outputDir = fullfile(fileparts(mfilename('fullpath')),'results',scene);
end
if nargin < 3 || isempty(opts), opts = struct(); end
if ~isfield(opts,'rank'), opts.rank = 8; end
if ~isfield(opts,'ridge'), opts.ridge = 0.05; end
if ~isfield(opts,'iterations'), opts.iterations = 40; end
if ~isfield(opts,'tolerance'), opts.tolerance = 1e-5; end
if ~isfield(opts,'topFraction'), opts.topFraction = 0.01; end
if ~isfield(opts,'minArea'), opts.minArea = 2; end
if ~isfield(opts,'lambdaScale'), opts.lambdaScale = 1.0; end
% Optional unlabeled Markov refinement (the four baselines are unchanged).
if ~isfield(opts,'markovEnabled'), opts.markovEnabled = false; end
if ~isfield(opts,'markovAlpha'), opts.markovAlpha = 0.85; end
if ~isfield(opts,'markovIterations'), opts.markovIterations = 5; end
assert(isscalar(opts.markovAlpha) && opts.markovAlpha>0 && opts.markovAlpha<=1);
assert(isscalar(opts.markovIterations) && opts.markovIterations>=0 && ...
    opts.markovIterations==floor(opts.markovIterations));
assert(exist(matFile,'file')==2, 'Dataset not found: %s',matFile);
assert(opts.rank >= 1 && opts.iterations >= 1 && opts.ridge > 0);
assert(opts.topFraction > 0 && opts.topFraction < 1);
assert(opts.lambdaScale > 0 && opts.minArea >= 1);
D = load(matFile);
assert(isfield(D,'data') && isfield(D,'map'), 'Expected data and map variables');
cube = double(D.data);
mask = D.map ~= 0;
[H,W,B] = size(cube);
assert(isequal(size(mask),[H W]),'Label map is not H x W');
assert(all(isfinite(cube(:))),'Non-finite pixels: remove invalid bands first');
N = H*W;
assert(N>=4 && B>=3,'Image is too small');
X = reshape(cube,N,B);
mu = mean(X,1); sd = std(X,0,1); sd(sd<1e-10)=1;
X = bsxfun(@rdivide,bsxfun(@minus,X,mu),sd);
rankUsed = min([opts.rank,B-1,N-1]);
[~,sceneName] = fileparts(matFile);
fprintf('\nScene %s (%d x %d x %d)\n',sceneName,H,W,B);

% 1. Regularized RX spectral Mahalanobis score.
tic;
C = (X'*X) / max(1,N-1);
reg = 1e-3*trace(C)/B+1e-8;
[R,p] = chol(C+reg*eye(B),'lower');
if p>0, error('RX covariance Cholesky failed'); end
Z = X/R'; rx = sum(Z.^2,2);
tRX = toc;

% Shared, deterministic orthogonal random initial factor basis.
rng(42,'twister');
[V0,~] = qr(randn(B,rankUsed),0);

% 2. Low-rank factorization residual.
tic;
[L0,lowHist] = lowrank_fit(X,opts.ridge,opts.iterations,opts.tolerance,V0);
lowScore = sqrt(sum((X-L0).^2,2));
tLow = toc;

lambda = opts.lambdaScale * 0.75*median(lowScore);
lambda = max(lambda, 1e-8);

% Higher RX rank -> lower group penalty, independent of labels.
[~,ind] = sort(rx,'ascend');
ranks = zeros(N,1);
ranks(ind) = ((1:N)'-0.5)/N;
weights = 1.5-ranks;

% 3 and 4. Fixed and RX-weighted sparse decomposition.
tic;
[Sfixed,hFixed] = group_sparse_fit(X,opts.ridge,lambda,ones(N,1), ...
    opts.iterations,opts.tolerance,V0);
tFixed=toc;
tic;
[Sadap,hAdaptive] = group_sparse_fit(X,opts.ridge,lambda,weights, ...
    opts.iterations,opts.tolerance,V0);
tAdaptive=toc;

scores = [rx,lowScore,sqrt(sum(Sfixed.^2,2)),sqrt(sum(Sadap.^2,2))];
methods = {'RX';'Low-rank residual';'Fixed group sparsity';'Adaptive group sparsity'};
auc = nan(4,1); ap = nan(4,1); prec=nan(4,1); recall=nan(4,1);
fpr=nan(4,1); rawPrec=nan(4,1); rawRecall=nan(4,1); rawFpr=nan(4,1);
regionHits=zeros(4,1); falseRegions=zeros(4,1); regionCount=zeros(4,1);
detected=cell(4,1); boxes=cell(4,1);
truth = mask(:);
for k=1:4
    [auc(k),ap(k)] = binary_metrics(truth,scores(:,k));
    [rawMask,~] = find_regions(scores(:,k),H,W,opts.topFraction,1);
    [rawPrec(k),rawRecall(k),rawFpr(k)] = mask_rates(rawMask(:),truth);
    [detected{k},boxes{k}] = find_regions(scores(:,k),H,W,opts.topFraction,opts.minArea);
    [regionHits(k),falseRegions(k)] = box_hits(boxes{k},mask);
    regionCount(k) = size(boxes{k},1);
    [prec(k),recall(k),fpr(k)] = mask_rates(detected{k}(:),truth);
end
runtime=[tRX;tLow;tFixed;tAdaptive];
metrics=table(methods,auc,ap,rawPrec,rawRecall,rawFpr,prec,recall,fpr, ...
    regionCount,regionHits,falseRegions,runtime, ...
    'VariableNames',{'Method','ROC_AUC','AveragePrecision', ...
    'RawTopFractionPrecision','RawTopFractionRecall','RawTopFractionFPR', ...
    'FilteredPrecision','FilteredRecall','FilteredFPR', ...
    'FlaggedRegionCount','RegionsOverlappingTruth','FalseAlarmRegions','Seconds'});
disp(metrics);
if ~exist(outputDir,'dir'), mkdir(outputDir); end
writetable(metrics,fullfile(outputDir,'metrics.csv'));

fractions=[0.005,0.01,0.02,0.05];
thresholdRows=cell(numel(fractions)*4,10); ix=0;
for fi=1:numel(fractions)
    fr=fractions(fi);
    for k=1:4
        [rawMask,~]=find_regions(scores(:,k),H,W,fr,1);
        [filtMask,bb]=find_regions(scores(:,k),H,W,fr,opts.minArea);
        [rp,rr,rf]=mask_rates(rawMask(:),truth);
        [fp,frc,ff]=mask_rates(filtMask(:),truth);
        [hits,falseBB]=box_hits(bb,mask);
        ix=ix+1;
        thresholdRows(ix,:)={methods{k},fr,rp,rr,rf,fp,frc,ff,hits,falseBB};
    end
end
thresholdTable=cell2table(thresholdRows,'VariableNames', ...
    {'Method','TopFraction','RawPrecision','RawRecall','RawFPR', ...
    'FilteredPrecision','FilteredRecall','FilteredFPR', ...
    'OverlappingRegions','FalseAlarmRegions'});
writetable(thresholdTable,fullfile(outputDir,'threshold_sensitivity.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1100 470]);
subplot(1,2,1);hold on;
for k=1:4
    rows=strcmp(thresholdTable.Method,methods{k});
    plot(100*thresholdTable.TopFraction(rows),thresholdTable.FilteredRecall(rows),'-o','LineWidth',1.4);
end
xlabel('Top-scoring pixels selected (%)');ylabel('Filtered recall');grid on;
legend(methods,'Location','best');title('Threshold sensitivity: recall');
subplot(1,2,2);hold on;
for k=1:4
    rows=strcmp(thresholdTable.Method,methods{k});
    plot(100*thresholdTable.TopFraction(rows),thresholdTable.FilteredFPR(rows),'-o','LineWidth',1.4);
end
xlabel('Top-scoring pixels selected (%)');ylabel('Filtered false-positive rate');grid on;
legend(methods,'Location','best');title('Threshold sensitivity: false alarms');
saveas(fig,fullfile(outputDir,'threshold_sensitivity.png'));close(fig);

idx = max(1,min(B,round([.75,.5,.25]*B)));
rgb = cube(:,:,idx);
for c=1:3
    ch=rgb(:,:,c); lo=min(ch(:)); hi=max(ch(:));
    rgb(:,:,c)=(ch-lo)/max(hi-lo,eps);
end
fig=figure('Visible','off','Position',[80 80 1400 760],'Color','w');
subplot(2,3,1); image(rgb); axis image off; title('False-colour scene');
subplot(2,3,2); imagesc(mask); axis image off; colormap(gca,gray); title('Reference mask (evaluation only)');
for k=1:4
    subplot(2,3,k+2); imagesc(reshape(scores(:,k),H,W));
    axis image off; colorbar; title(sprintf('%s | AUC %.4f',methods{k},auc(k)));
end
saveas(fig,fullfile(outputDir,'comparison.png')); close(fig);

fig=figure('Visible','off','Position',[80 80 1400 760],'Color','w');
subplot(2,3,1);image(rgb);axis image off;title('Source (false colour)');
subplot(2,3,2);imagesc(mask);axis image off;colormap(gca,gray);title('Reference only');
for k=1:4
    subplot(2,3,k+2);
    normalized = normalize_rank(scores(:,k));
    imagesc(reshape(normalized,H,W),[0,1]); axis image off; colorbar;
    title(methods{k});
end
saveas(fig,fullfile(outputDir,'rank_normalized_heatmaps.png'));close(fig);

fig=figure('Visible','off','Position',[80 80 1300 650],'Color','w');
for k=1:4
    subplot(2,2,k); image(rgb); axis image off; hold on;
    bb=boxes{k};
    for j=1:size(bb,1)
        rectangle('Position',bb(j,:),'EdgeColor','r','LineWidth',1.25);
    end
    title(sprintf('%s: %d flagged regions',methods{k},size(bb,1)));
end
saveas(fig,fullfile(outputDir,'flagged_regions.png'));close(fig);

fig=figure('Visible','off','Color','w');
plot(lowHist,'LineWidth',1.5); hold on;
plot(hFixed,'LineWidth',1.5); plot(hAdaptive,'LineWidth',1.5);
xlabel('Iteration');ylabel('Objective function value'); grid on;
legend('Low rank','Fixed sparse','Adaptive sparse','Location','best');
title('Objective traces (different objectives; not directly comparable)');
saveas(fig,fullfile(outputDir,'optimization.png'));close(fig);

%% Markov spatial score refinement, applied after all four original methods.
markov=struct('enabled',false);
if opts.markovEnabled
    stdCube=reshape(X,H,W,B);
    refinedScores=zeros(N,4); markovSeconds=zeros(4,1);
    for k=1:4
        watch=tic;
        [map,markovInfo]=markov_refine_scores(reshape(scores(:,k),H,W), ...
            stdCube,opts.markovAlpha,opts.markovIterations);
        markovSeconds(k)=toc(watch);
        refinedScores(:,k)=map(:);
    end
    compareMethods=[methods;methods];
    versions=[repmat({'Original'},4,1);repmat({'Markov'},4,1)];
    allScores=[scores,refinedScores];
    nVersions=8;
    compareAUC=zeros(nVersions,1);compareAP=zeros(nVersions,1);
    rawPrecision=zeros(nVersions,1);rawRecall=zeros(nVersions,1);
    rawFPR=zeros(nVersions,1);filteredPrecision=zeros(nVersions,1);
    filteredRecall=zeros(nVersions,1);filteredFPR=zeros(nVersions,1);
    boxesCount=zeros(nVersions,1);boxesHit=zeros(nVersions,1);
    falseBoxes=zeros(nVersions,1);
    compareSeconds=[runtime;runtime+markovSeconds];
    for k=1:nVersions
        sc=allScores(:,k);
        [compareAUC(k),compareAP(k)]=binary_metrics(truth,sc);
        [raw,~]=find_regions(sc,H,W,opts.topFraction,1);
        [filtered,bb]=find_regions(sc,H,W,opts.topFraction,opts.minArea);
        [rawPrecision(k),rawRecall(k),rawFPR(k)]=mask_rates(raw(:),truth);
        [filteredPrecision(k),filteredRecall(k),filteredFPR(k)]= ...
            mask_rates(filtered(:),truth);
        boxesCount(k)=size(bb,1);
        [boxesHit(k),falseBoxes(k)]=box_hits(bb,mask);
    end
    markovMetrics=table(compareMethods,versions,compareAUC,compareAP, ...
        rawPrecision,rawRecall,rawFPR,filteredPrecision,filteredRecall, ...
        filteredFPR,boxesCount,boxesHit,falseBoxes,compareSeconds, ...
        'VariableNames',{'Method','Version','ROC_AUC','AveragePrecision', ...
        'RawTopFractionPrecision','RawTopFractionRecall','RawTopFractionFPR', ...
        'FilteredPrecision','FilteredRecall','FilteredFPR', ...
        'FlaggedRegionCount','RegionsOverlappingTruth','FalseAlarmRegions','Seconds'});
    writetable(markovMetrics,fullfile(outputDir,'markov_metrics.csv'));

    fractionOptions=[0.005 0.01 0.02 0.05];
    sensitivityRows=cell(numel(fractionOptions)*nVersions,12);row=0;
    for fi=1:numel(fractionOptions)
        fraction=fractionOptions(fi);
        for k=1:nVersions
            sc=allScores(:,k);
            [raw,~]=find_regions(sc,H,W,fraction,1);
            [filtered,bb]=find_regions(sc,H,W,fraction,opts.minArea);
            [rp,rr,rf]=mask_rates(raw(:),truth);
            [fp,fr,ff]=mask_rates(filtered(:),truth);
            [hits,falses]=box_hits(bb,mask);
            row=row+1;
            sensitivityRows(row,:)={compareMethods{k},versions{k},fraction, ...
                rp,rr,rf,fp,fr,ff,size(bb,1),hits,falses};
        end
    end
    markovThresholds=cell2table(sensitivityRows,'VariableNames', ...
        {'Method','Version','TopFraction','RawPrecision','RawRecall','RawFPR', ...
        'FilteredPrecision','FilteredRecall','FilteredFPR', ...
        'RegionCount','OverlappingRegions','FalseAlarmRegions'});
    writetable(markovThresholds,fullfile(outputDir,'markov_threshold_sensitivity.csv'));
    fig=figure('Visible','off','Color','w','Position',[50 50 1500 650]);
    for k=1:nVersions
        subplot(2,4,k);
        imagesc(reshape(normalize_rank(allScores(:,k)),H,W),[0 1]);
        axis image off;colorbar;
        if k<=4,version='Original';else,version='Markov';end
        title(sprintf('%s | %s | AUC %.4f',version, ...
            methods{mod(k-1,4)+1},compareAUC(k)));
    end
    saveas(fig,fullfile(outputDir,'markov_comparison.png'));close(fig);
    markov=struct('enabled',true,'alpha',opts.markovAlpha, ...
        'iterations',opts.markovIterations,'scores',refinedScores, ...
        'metrics',markovMetrics,'thresholdSensitivity',markovThresholds, ...
        'extraSeconds',markovSeconds,'transitionInfo',markovInfo);
end

result=struct('scene',sceneName,'metrics',metrics,'scores',scores,'imageSize',[H W B], ...
    'weights',weights,'lambda',lambda,'lowRankObjective',lowHist, ...
    'fixedObjective',hFixed,'adaptiveObjective',hAdaptive,'boxes',{boxes}, ...
    'topFraction',opts.topFraction,'rankUsed',rankUsed,'ridge',opts.ridge, ...
    'lambdaScale',opts.lambdaScale,'thresholdSensitivity',thresholdTable, ...
    'rawTopFractionPrecision',rawPrec,'filteredPrecision',prec,'markov',markov);
save(fullfile(outputDir,'results.mat'),'result','-v7');
end

function [L,history]=lowrank_fit(X,gamma,maxIter,tol,V)
[N,~]=size(X);r=size(V,2);U=zeros(N,r);history=zeros(maxIter,1);
last=inf;
for t=1:maxIter
    U=(X*V)/(V'*V+gamma*eye(r));
    V=(X'*U)/(U'*U+gamma*eye(r));
    L=U*V';
    obj=.5*norm(X-L,'fro')^2+.5*gamma*(norm(U,'fro')^2+norm(V,'fro')^2);
    history(t)=obj;
    if isfinite(last) && abs(last-obj)/max(1,last)<tol
        history=history(1:t); return;
    end
    last=obj;
end
end

function [S,history]=group_sparse_fit(X,gamma,lambda,w,maxIter,tol,V)
[N,~]=size(X); r=size(V,2);U=zeros(N,r);S=zeros(size(X));
history=zeros(maxIter,1);last=inf;
for t=1:maxIter
    Y=X-S;
    U=(Y*V)/(V'*V+gamma*eye(r));
    V=(Y'*U)/(U'*U+gamma*eye(r));
    E=X-U*V';mag=sqrt(sum(E.^2,2));
    factor=max(0,1-(lambda*w)./max(mag,eps));
    S=bsxfun(@times,E,factor);
    residual=X-U*V'-S;
    obj=.5*norm(residual,'fro')^2+.5*gamma*(norm(U,'fro')^2+norm(V,'fro')^2) ...
        +lambda*sum(w.*sqrt(sum(S.^2,2)));
    history(t)=obj;
    if isfinite(last) && abs(last-obj)/max(1,last)<tol
        history=history(1:t);return;
    end
    last=obj;
end
end

function [auc,ap]=binary_metrics(truth,score)
truth=logical(truth(:));score=score(:);
assert(all(isfinite(score)),'Non-finite anomaly scores');
p=sum(truth);q=sum(~truth);
if p==0 || q==0, auc=NaN; ap=NaN; return; end
n=numel(score);
[sorted,idx]=sort(score,'ascend');ranks=zeros(n,1);i=1;
while i<=n
    j=i;while j<n && sorted(j+1)==sorted(i), j=j+1;end
    ranks(idx(i:j))=(i+j)/2;i=j+1;
end
auc=(sum(ranks(truth))-p*(p+1)/2)/(p*q);
[desc,idx]=sort(score,'descend');labels=truth(idx);
TP=0;FP=0;ap=0;prevRecall=0;i=1;
while i<=n
    j=i;while j<n && desc(j+1)==desc(i),j=j+1;end
    TP=TP+sum(labels(i:j)); FP=FP+sum(~labels(i:j));
    rec=TP/p; precision=TP/(TP+FP);
    ap=ap+(rec-prevRecall)*precision;prevRecall=rec;i=j+1;
end
end

function r=normalize_rank(s)
s=s(:);n=numel(s);[ordered,ix]=sort(s,'ascend');r=zeros(n,1);i=1;
while i<=n
  j=i;while j<n && ordered(j+1)==ordered(i),j=j+1;end
  r(ix(i:j))=((i+j)/2-.5)/n;i=j+1;
end
end

function [mask,boxes]=find_regions(score,H,W,fraction,minArea)
% Fixed top fraction of pixels; no ground-truth tuning. 8-neighbour BFS.
N=H*W;howMany=max(1,ceil(fraction*N));
[~,idx]=sort(score(:),'descend');mask=false(H,W);mask(idx(1:howMany))=true;
visited=false(H,W); kept=false(H,W);boxes=zeros(0,4);
for seed=1:N
    if ~mask(seed) || visited(seed),continue;end
    queue=zeros(howMany,1);head=1;tail=1;queue(1)=seed;visited(seed)=true;
    pixels=zeros(howMany,1);count=0;
    while head<=tail
        cur=queue(head);head=head+1;count=count+1;pixels(count)=cur;
        [rr,cc]=ind2sub([H,W],cur);
        for dr=-1:1
            for dc=-1:1
                if dr==0 && dc==0,continue;end
                nr=rr+dr;nc=cc+dc;
                if nr<1 || nr>H || nc<1 || nc>W,continue;end
                neighbor=sub2ind([H W],nr,nc);
                if mask(neighbor) && ~visited(neighbor)
                    tail=tail+1;queue(tail)=neighbor;visited(neighbor)=true;
                end
            end
        end
    end
    if count<minArea,continue;end
    part=pixels(1:count);kept(part)=true;
    [rr,cc]=ind2sub([H W],part);
    boxes(end+1,:)=[min(cc)-.5,min(rr)-.5,max(cc)-min(cc)+1,max(rr)-min(rr)+1]; %#ok<AGROW>
end
mask=kept;
end

function [p,r,fpr]=mask_rates(pred,truth)
pred=logical(pred(:));truth=logical(truth(:));
TP=sum(pred & truth);FP=sum(pred & ~truth);
FN=sum(~pred & truth);TN=sum(~pred & ~truth);
p=TP/max(1,TP+FP); r=TP/max(1,TP+FN); fpr=FP/max(1,FP+TN);
end

function [hits,falseAlarms]=box_hits(boxes,truth)
% A predicted box hits when it overlaps a reference-positive pixel.
[H,W]=size(truth); hits=0;
for i=1:size(boxes,1)
    bb=boxes(i,:);
    c1=max(1,ceil(bb(1)+0.5)); r1=max(1,ceil(bb(2)+0.5));
    c2=min(W,floor(bb(1)+bb(3)-0.5));
    r2=min(H,floor(bb(2)+bb(4)-0.5));
    if c1<=c2 && r1<=r2 && any(any(truth(r1:r2,c1:c2)))
        hits=hits+1;
    end
end
falseAlarms=size(boxes,1)-hits;
end
