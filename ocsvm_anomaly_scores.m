function [anomalyScores, details] = ocsvm_anomaly_scores(X, opts)
%OCSVM_ANOMALY_SCORES Unsupervised one-class SVM spectral anomaly scores.
%   X: N x B preprocessed (band-standardized) pixel spectra.
%   Larger returned scores indicate MORE anomalous spectra.
%   Requires MATLAB Statistics and Machine Learning Toolbox (fitcsvm).
%   Ground truth and RX rankings are NOT used to fit the SVM.
%
if nargin < 2 || isempty(opts), opts=struct(); end
if ~isfield(opts,'svmTrainMax'), opts.svmTrainMax=2000; end
if ~isfield(opts,'svmOutlierFraction'), opts.svmOutlierFraction=0.05; end
if ~isfield(opts,'svmSeed'), opts.svmSeed=42; end
if ~isfield(opts,'svmKernelScale'), opts.svmKernelScale='auto'; end
assert(isnumeric(X) && ismatrix(X) && all(isfinite(X(:))), ...
    'X must be a finite, numeric N x B matrix');
assert(opts.svmTrainMax>=20 && opts.svmTrainMax==floor(opts.svmTrainMax));
assert(opts.svmOutlierFraction>0 && opts.svmOutlierFraction<1);
if exist('fitcsvm','file')~=2
    error('One-class SVM requires Statistics and Machine Learning Toolbox (fitcsvm).');
end
N=size(X,1); nTrain=min(N,opts.svmTrainMax);
% Deterministic unlabeled subsample to bound Gaussian-kernel training cost.
% Restore RNG state so existing project random initialization is unaffected.
oldState=rng; cleanRng=onCleanup(@()rng(oldState)); %#ok<NASGU>
rng(opts.svmSeed,'twister');
ids=randperm(N,nTrain);
tic;
model=fitcsvm(X(ids,:),ones(nTrain,1), ...
    'KernelFunction','gaussian','KernelScale',opts.svmKernelScale, ...
    'Standardize',false,'OutlierFraction',opts.svmOutlierFraction);
trainingSeconds=toc;
tic;
[~,decisionScore]=predict(model,X);
% MATLAB fitcsvm one-class: negative decision scores are outliers.
% Negate so our convention matches other four methods (higher = anomaly).
assert(size(decisionScore,2)==1,'Unexpected one-class SVM score shape');
anomalyScores=-double(decisionScore(:,1));
assert(numel(anomalyScores)==N && all(isfinite(anomalyScores)));
predictionSeconds=toc;
details=struct('trainingCount',nTrain,'totalCount',N, ...
    'trainingSeconds',trainingSeconds,'predictionSeconds',predictionSeconds, ...
    'outlierFraction',opts.svmOutlierFraction, ...
    'kernel','gaussian','kernelScale',model.KernelParameters.Scale, ...
    'seed',opts.svmSeed,'model',model);
end
