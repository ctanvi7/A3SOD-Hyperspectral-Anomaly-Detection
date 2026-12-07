% Optional one-factor-at-a-time robustness study on Airport-1.
% Diagnostic only: do NOT tune on these labels and claim unbiased test results.
clear;clc;
root=fileparts(mfilename('fullpath')); addpath(root);
dataFile=fullfile(root,'data','abu-airport-1.mat');
if exist(dataFile,'file')~=2
    [name,folder]=uigetfile('*.mat','Choose ABU Airport-1 dataset');
    if isequal(name,0),error('No dataset selected');end
    dataFile=fullfile(folder,name);
end
outRoot=fullfile(root,'results','robustness');
if ~exist(outRoot,'dir'),mkdir(outRoot);end
% One reference configuration plus two changes in each parameter.
labels={'Baseline','Rank_4','Rank_12','Ridge_0p01','Ridge_0p2', ...
        'Lambda_0p5','Lambda_1p5'};
rankValues=[8 4 12 8 8 8 8];
ridgeValues=[.05 .05 .05 .01 .20 .05 .05];
lambdaScales=[1 1 1 1 1 .5 1.5];
T=table();
for i=1:numel(labels)
    opt=struct('rank',rankValues(i),'ridge',ridgeValues(i), ...
        'lambdaScale',lambdaScales(i),'iterations',40,'topFraction',.01,'minArea',2);
    fprintf('\nRobustness experiment %d/%d: %s\n',i,numel(labels),labels{i});
    res=run_a3sod(dataFile,fullfile(outRoot,labels{i}),opt);
    t=res.metrics;
    t.Experiment=repmat(labels(i),height(t),1);
    t.Rank=repmat(rankValues(i),height(t),1);
    t.Ridge=repmat(ridgeValues(i),height(t),1);
    t.LambdaScale=repmat(lambdaScales(i),height(t),1);
    t=movevars(t,{'Experiment','Rank','Ridge','LambdaScale'},'Before',1);
    T=[T;t]; %#ok<AGROW>
end
writetable(T,fullfile(outRoot,'parameter_sensitivity.csv'));
method={'RX','Low-rank residual','Fixed group sparsity','Adaptive group sparsity'};
fig=figure('Visible','off','Position',[100 100 1150 600],'Color','w');
for m=1:4
    subplot(2,2,m);
    r=strcmp(T.Method,method{m});
    vals=T.ROC_AUC(r);
    bar(vals);xticks(1:numel(labels));xticklabels(labels);xtickangle(45);
    ylabel('ROC-AUC');title(method{m});grid on;
end
saveas(fig,fullfile(outRoot,'parameter_sensitivity_ROC_AUC.png'));close(fig);
fprintf('\nSensitivity study finished. Outputs: %s\n',outRoot);
