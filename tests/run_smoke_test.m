% Smoke test using synthetic data. NOT benchmark evidence.
clear;clc;
root=fileparts(fileparts(mfilename('fullpath')));
addpath(root);
rng(7,'twister');H=16;W=16;B=12;N=H*W;r=3;
U=randn(N,r);V=randn(B,r);
X=U*V'+0.05*randn(N,B);
mask=false(H,W);mask(5:7,10:12)=true;
X(mask(:),:)=X(mask(:),:)+4*repmat(linspace(-1,1,B),sum(mask(:)),1);
data=reshape(X,[H W B]);map=mask;
testFile=fullfile(tempdir,'a3sod_synthetic_test.mat');
save(testFile,'data','map');
options=struct('rank',3,'iterations',12,'topFraction',0.05, ...
    'markovEnabled',true,'markovAlpha',0.85,'markovIterations',5);
out=fullfile(tempdir,'a3sod_smoke_results');
res=run_a3sod(testFile,out,options);
assert(height(res.metrics)==4);
assert(all(isfinite(res.metrics.ROC_AUC)));
assert(exist(fullfile(out,'flagged_regions.png'),'file')==2);
assert(all(res.metrics.ROC_AUC>=0 & res.metrics.ROC_AUC<=1));
assert(exist(fullfile(out,'threshold_sensitivity.csv'),'file')==2);
assert(exist(fullfile(out,'threshold_sensitivity.png'),'file')==2);
assert(height(res.thresholdSensitivity)==16);
assert(all(res.metrics.RawTopFractionRecall >= res.metrics.FilteredRecall-1e-12));
assert(all(res.metrics.FalseAlarmRegions+res.metrics.RegionsOverlappingTruth ...
    == res.metrics.FlaggedRegionCount));
assert(res.markov.enabled);
assert(height(res.markov.metrics)==8);
assert(size(res.markov.scores,1)==H*W && size(res.markov.scores,2)==4);
assert(all(isfinite(res.markov.scores(:))));
assert(all(res.markov.metrics.ROC_AUC>=0 & res.markov.metrics.ROC_AUC<=1));
assert(exist(fullfile(out,'markov_metrics.csv'),'file')==2);
assert(exist(fullfile(out,'markov_threshold_sensitivity.csv'),'file')==2);
assert(exist(fullfile(out,'markov_comparison.png'),'file')==2);
fprintf('SMOKE TEST PASSED (synthetic only).\n');
