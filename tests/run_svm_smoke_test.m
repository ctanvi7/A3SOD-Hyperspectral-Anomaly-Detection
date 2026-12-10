% One-Class SVM + Markov synthetic smoke test (not benchmark evidence).
clear;clc;
root=fileparts(fileparts(mfilename('fullpath')));addpath(root);
rng(7,'twister');H=16;W=16;B=12;N=H*W;
X=randn(N,B);
X(1:10,:)=X(1:10,:)+3;
opts=struct('svmTrainMax',150,'svmOutlierFraction',0.05,'svmSeed',42);
[s,info]=ocsvm_anomaly_scores(X,opts);
assert(isequal(size(s),[N 1]) && all(isfinite(s)));
assert(info.trainingCount==150);
[m,~]=markov_refine_scores(reshape(s,H,W),reshape(X,H,W,B),0.85,5);
assert(isequal(size(m),[H W]) && all(isfinite(m(:))));
fprintf('SVM synthetic smoke test passed. This is NOT a benchmark validation.\n');
