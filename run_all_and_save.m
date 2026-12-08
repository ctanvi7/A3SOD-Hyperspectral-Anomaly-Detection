% Run all five ABU scenes; execute from any current MATLAB folder.
% Threshold sensitivity is evaluated after fitting (not used to tune detectors).
clear; clc;
root=fileparts(mfilename('fullpath'));
addpath(root);
dataFolder=fullfile(root,'data');
files={'abu-airport-1.mat','abu-airport-2.mat','abu-beach-2.mat', ...
       'abu-urban-1.mat','abu-urban-3.mat'};
if ~exist(fullfile(dataFolder,files{1}),'file')
    selected=uigetdir(pwd,'Select folder containing all five ABU .mat files');
    if isequal(selected,0),error('No dataset folder selected');end
    dataFolder=selected;
end
outRoot=fullfile(root,'results');
if ~exist(outRoot,'dir'),mkdir(outRoot);end
% Evaluate both the original and Markov-refined score maps.
markovOpts=struct('markovEnabled',true,'markovAlpha',0.85,'markovIterations',5);
markovAll=table();
T=table();
for k=1:numel(files)
    path=fullfile(dataFolder,files{k});
    assert(exist(path,'file')==2,'Missing dataset: %s',path);
    [~,scene]=fileparts(files{k});
    res=run_a3sod(path,fullfile(outRoot,scene),markovOpts);
    markovRows=res.markov.metrics;
    markovRows.Dataset=repmat({scene},height(markovRows),1);
    markovRows=movevars(markovRows,'Dataset','Before',1);
    markovAll=[markovAll;markovRows]; %#ok<AGROW>
    t=res.metrics;
    t.Dataset=repmat({scene},height(t),1);
    t=movevars(t,'Dataset','Before',1);
    T=[T;t]; %#ok<AGROW>
end
writetable(T,fullfile(outRoot,'all_20_results.csv'));
% Eight versions per scene: four original and four refined = 40 results.
writetable(markovAll,fullfile(outRoot,'markov_all_40_results.csv'));
markovKeys=markovAll(:,{'Method','Version'});
[uniqueKeys,~,keyId]=unique(markovKeys,'rows','stable');
meanMarkovAUC=zeros(height(uniqueKeys),1);
meanMarkovAP=zeros(height(uniqueKeys),1);
meanMarkovSeconds=zeros(height(uniqueKeys),1);
meanMarkovPrecision=zeros(height(uniqueKeys),1);
meanMarkovFalseBoxes=zeros(height(uniqueKeys),1);
for m=1:height(uniqueKeys)
    pick=keyId==m;
    meanMarkovAUC(m)=mean(markovAll.ROC_AUC(pick));
    meanMarkovAP(m)=mean(markovAll.AveragePrecision(pick));
    meanMarkovSeconds(m)=mean(markovAll.Seconds(pick));
    meanMarkovPrecision(m)=mean(markovAll.RawTopFractionPrecision(pick));
    meanMarkovFalseBoxes(m)=mean(markovAll.FalseAlarmRegions(pick));
end
markovSummary=[uniqueKeys,table(meanMarkovAUC,meanMarkovAP, ...
    meanMarkovSeconds,meanMarkovPrecision,meanMarkovFalseBoxes, ...
    'VariableNames',{'MeanROC_AUC','MeanAveragePrecision', ...
    'MeanSeconds','MeanRawTopFractionPrecision','MeanFalseAlarmRegions'})];
writetable(markovSummary,fullfile(outRoot,'markov_method_summary.csv'));

methodNames=T.Method(1:4);
meanAUC=zeros(4,1);meanAP=zeros(4,1);meanSeconds=zeros(4,1);
for m=1:4
    rows=strcmp(T.Method,methodNames{m});
    meanAUC(m)=mean(T.ROC_AUC(rows));
    meanAP(m)=mean(T.AveragePrecision(rows));
    meanSeconds(m)=mean(T.Seconds(rows));
end
means=table(methodNames,meanAUC,meanAP,meanSeconds, ...
    'VariableNames',{'Method','MeanROC_AUC','MeanAveragePrecision','MeanSeconds'});
writetable(means,fullfile(outRoot,'method_summary.csv'));
vars={'ROC_AUC','AveragePrecision','Seconds'};
labels={'ROC-AUC','Average precision','Runtime (s)'};
for j=1:numel(vars)
    subplotTitle=labels{j};
    data=zeros(numel(files),4);
    for i=1:numel(files)
        scene=files{i}(1:end-4);
        rows=strcmp(T.Dataset,scene);
        values=T.(vars{j});
        data(i,:)=values(rows)';
    end
    fig=figure('Visible','off','Position',[80 80 1100 600],'Color','w');
    bar(data);xticks(1:numel(files));
    xticklabels(strrep(files,'.mat',''));xtickangle(30);
    ylabel(subplotTitle);grid on;
    legend(T.Method(1:4),'Location','bestoutside');
    title(['Five-scene comparison — ' subplotTitle]);
    saveas(fig,fullfile(outRoot,[vars{j} '_comparison.png']));close(fig);
end
fprintf('\nALL 20 RUNS COMPLETE. Results in: %s\n',outRoot);
disp(means);
fprintf('MARKOV: 40 comparison rows saved in markov_all_40_results.csv.\\n');
disp(markovSummary);
