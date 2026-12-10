%RUN_SVM_AND_COMPARE Evaluate 4 statistical/sparse methods and one-class SVM on ABU data.
% Run after opening project folder in MATLAB: run_svm_and_compare
% Requires Statistics and Machine Learning Toolbox for one-class fitcsvm.
% Results are stored in results_svm/ without modifying baseline outputs.
clear; clc;
root=fileparts(mfilename('fullpath')); addpath(root);
files={'abu-airport-1.mat','abu-airport-2.mat','abu-beach-2.mat', ...
    'abu-urban-1.mat','abu-urban-3.mat'};
dataDir=fullfile(root,'data');
if exist(fullfile(dataDir,files{1}),'file')~=2
    selected=uigetdir(pwd,'Select directory with five ABU .mat files');
    if isequal(selected,0),error('A dataset directory is required');end
    dataDir=selected;
end
outDir=fullfile(root,'results_svm');
if exist(outDir,'dir')~=7,mkdir(outDir);end
options=struct('markovEnabled',true,'markovAlpha',0.85, ...
    'markovIterations',5,'svmTrainMax',2000, ...
    'svmOutlierFraction',0.05,'svmSeed',42);
allRows=table();
for fi=1:numel(files)
    src=fullfile(dataDir,files{fi});
    assert(exist(src,'file')==2,'Missing data: %s',src);
    [~,scene]=fileparts(src);
    dest=fullfile(outDir,scene);
    fprintf('\n--- Scene %d/5: %s ---\n',fi,scene);
    % Baseline calculated using the same four detector implementations.
    base=run_a3sod(src,dest,options);
    D=load(src,'data','map');
    cube=double(D.data); [H,W,B]=size(cube); N=H*W;
    X=reshape(cube,N,B);
    mu=mean(X,1); sd=std(X,0,1); sd(sd<1e-10)=1;
    X=bsxfun(@rdivide,bsxfun(@minus,X,mu),sd);
    [svmScores,svmInfo]=ocsvm_anomaly_scores(X,options);
    [svmRefined,~]=markov_refine_scores(reshape(svmScores,H,W), ...
        reshape(X,H,W,B),options.markovAlpha,options.markovIterations);
    svmRefined=svmRefined(:);
    baseRows=base.markov.metrics;
    baseRows.Dataset=repmat({scene},height(baseRows),1);
    baseRows=movevars(baseRows,'Dataset','Before',1);
    newRows=baseRows([],:);
    svmMethods={'One-Class SVM';'One-Class SVM'};
    svmVersions={'Original';'Markov'};
    candidateScores=[svmScores,svmRefined];
    for ver=1:2
        score=candidateScores(:,ver);
        [auc,ap]=svm_auc_ap(D.map(:)~=0,score);
        [rp,rr,rf]=svm_mask_metrics(score,D.map(:)~=0,0.01);
        [fp,fr,ff,regionCount,hits,falseCount]= ...
            svm_region_metrics(score,D.map~=0,0.01,2);
        row=baseRows(1,:);
        row.Dataset={scene};
        row.Method=svmMethods(ver);
        row.Version=svmVersions(ver);
        row.ROC_AUC=auc;
        row.AveragePrecision=ap;
        row.RawTopFractionPrecision=rp;
        row.RawTopFractionRecall=rr;
        row.RawTopFractionFPR=rf;
        row.FilteredPrecision=fp;
        row.FilteredRecall=fr;
        row.FilteredFPR=ff;
        row.FlaggedRegionCount=regionCount;
        row.RegionsOverlappingTruth=hits;
        row.FalseAlarmRegions=falseCount;
        row.Seconds=svmInfo.trainingSeconds+svmInfo.predictionSeconds;
        if ver==2
            tic;
            markov_refine_scores(reshape(svmScores,H,W), ...
                reshape(X,H,W,B),options.markovAlpha,options.markovIterations);
            row.Seconds=row.Seconds+toc;
        end
        newRows=[newRows;row]; %#ok<AGROW>
    end
    combined=[baseRows;newRows];
    writetable(combined,fullfile(dest,'five_method_metrics.csv'));
    save(fullfile(dest,'svm_results.mat'),'svmScores','svmRefined', ...
        'svmInfo','-v7');
    allRows=[allRows;combined]; %#ok<AGROW>
    fprintf('SVM AUC %.5f -> %.5f; AP %.5f -> %.5f\n', ...
        newRows.ROC_AUC(1),newRows.ROC_AUC(2), ...
        newRows.AveragePrecision(1),newRows.AveragePrecision(2));
end
writetable(allRows,fullfile(outDir,'all_50_results.csv'));
[keys,~,keyNumber]=unique(allRows(:,{'Method','Version'}),'rows','stable');
meanAUC=zeros(height(keys),1);meanAP=meanAUC;meanSeconds=meanAUC;
for i=1:height(keys)
    selected=(keyNumber==i);
    meanAUC(i)=mean(allRows.ROC_AUC(selected));
    meanAP(i)=mean(allRows.AveragePrecision(selected));
    meanSeconds(i)=mean(allRows.Seconds(selected));
end
summary=[keys,table(meanAUC,meanAP,meanSeconds,'VariableNames', ...
    {'MeanROC_AUC','MeanAveragePrecision','MeanSeconds'})];
writetable(summary,fullfile(outDir,'five_method_summary.csv'));
for metric={'MeanROC_AUC','MeanAveragePrecision'}
    f=figure('Visible','off','Color','w','Position',[80 80 1100 600]);
    data=zeros(5,2);
    names={'RX','Low-rank residual','Fixed group sparsity', ...
        'Adaptive group sparsity','One-Class SVM'};
    for i=1:5
        for v=1:2
            version={'Original','Markov'};
            idx=strcmp(summary.Method,names{i}) & strcmp(summary.Version,version{v});
            assert(sum(idx)==1,'Missing method/version summary row');
            data(i,v)=summary.(metric{1})(idx);
        end
    end
    bar(data);grid on;
    set(gca,'XTick',1:5,'XTickLabel',names);xtickangle(20);
    legend({'Original','Markov'},'Location','best');
    ylabel(strrep(metric{1},'_',' '));
    title('Five-scene means: five detectors including One-Class SVM');
    saveas(f,fullfile(outDir,[metric{1} '.png']));close(f);
end
fprintf('\nSaved %d evaluation records to %s\n',height(allRows),outDir);
disp(summary);

function [auc,ap]=svm_auc_ap(truth,score)
truth=logical(truth(:));score=double(score(:));
assert(numel(truth)==numel(score) && all(isfinite(score)));
p=sum(truth); q=sum(~truth);
if p==0||q==0,auc=NaN;ap=NaN;return;end
[s,idx]=sort(score,'ascend');r=zeros(numel(s),1);i=1;
while i<=numel(s)
    j=i;while j<numel(s)&&s(j+1)==s(i),j=j+1;end
    r(idx(i:j))=(i+j)/2;i=j+1;
end
auc=(sum(r(truth))-p*(p+1)/2)/(p*q);
[s,idx]=sort(score,'descend');y=truth(idx);tp=0;fp=0;ap=0;last=0;i=1;
while i<=numel(s)
    j=i;while j<numel(s)&&s(j+1)==s(i),j=j+1;end
    tp=tp+sum(y(i:j));fp=fp+sum(~y(i:j));
    current=tp/p;ap=ap+(current-last)*(tp/(tp+fp));last=current;i=j+1;
end
end

function [precision,recall,fpr]=svm_mask_metrics(score,truth,fraction)
truth=logical(truth(:));N=numel(score);pred=false(N,1);
[~,idx]=sort(score(:),'descend');pred(idx(1:max(1,ceil(N*fraction))))=true;
[precision,recall,fpr]=svm_rates(pred,truth);
end

function [precision,recall,fpr,regionCount,hits,falseCount]= ...
    svm_region_metrics(score,truth,fraction,minArea)
% 8-connected components; identical box-overlap concept to original study.
[H,W]=size(truth);N=H*W;pred=false(H,W);
[~,idx]=sort(score(:),'descend');pred(idx(1:max(1,ceil(N*fraction))))=true;
vis=false(H,W);filtered=false(H,W);hits=0;falseCount=0;regionCount=0;
for seed=1:N
    if ~pred(seed)||vis(seed),continue;end
    todo=zeros(nnz(pred),1);todo(1)=seed;head=1;tail=1;vis(seed)=true;
    while head<=tail
        cur=todo(head);head=head+1;[r,c]=ind2sub([H,W],cur);
        for dr=-1:1
            for dc=-1:1
                if dr==0&&dc==0,continue;end
                nr=r+dr;nc=c+dc;
                if nr<1||nr>H||nc<1||nc>W,continue;end
                ix=sub2ind([H,W],nr,nc);
                if pred(ix)&&~vis(ix),tail=tail+1;todo(tail)=ix;vis(ix)=true;end
            end
        end
    end
    component=todo(1:tail);
    if numel(component)<minArea,continue;end
    filtered(component)=true;regionCount=regionCount+1;
    [rr,cc]=ind2sub([H,W],component);
    truthInBox=truth(min(rr):max(rr),min(cc):max(cc));
    if any(truthInBox(:)),hits=hits+1;else,falseCount=falseCount+1;end
end
[precision,recall,fpr]=svm_rates(filtered(:),truth(:));
end

function [p,r,fpr]=svm_rates(pred,truth)
pred=logical(pred(:));truth=logical(truth(:));
tp=sum(pred&truth);fp=sum(pred&~truth);
fn=sum(~pred&truth);tn=sum(~pred&~truth);
p=tp/max(1,tp+fp);r=tp/max(1,tp+fn);fpr=fp/max(1,fp+tn);
end
