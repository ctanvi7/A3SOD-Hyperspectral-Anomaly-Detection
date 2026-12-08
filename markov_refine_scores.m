function [refinedMap, info] = markov_refine_scores(scoreMap, cube, alpha, iterations)
%MARKOV_REFINE_SCORES Spatially refine hyperspectral anomaly scores.
%   [R,INFO] = MARKOV_REFINE_SCORES(S, CUBE, ALPHA, ITERATIONS)
%   S: H-by-W anomaly score map (higher means more anomalous).
%   CUBE: H-by-W-by-B spectral cube (prefer standardized bands).
%   ALPHA: strength of original scores, 0 < ALPHA <= 1 (default 0.85).
%   ITERATIONS: number of diffusion steps (default 5).
%
%   Implements s(t+1) = alpha*s0 + (1-alpha)*P*s(t), where P is
%   row-stochastic, with 4-neighbor, spectral-similarity transitions.
%   This is UNSUPERVISED: no reference mask is used.
%   Requires base MATLAB; no image-processing toolbox is necessary.
%
%   IMPORTANT: test with exactly the same evaluation used for original
%   scores. It may decrease sensitivity to single-pixel anomalies.

if nargin < 3 || isempty(alpha), alpha = 0.85; end
if nargin < 4 || isempty(iterations), iterations = 5; end
validateattributes(scoreMap, {'numeric'}, {'real','nonempty','2d','finite'}, mfilename, 'scoreMap');
validateattributes(cube, {'numeric'}, {'real','nonempty','finite'}, mfilename, 'cube');
validateattributes(alpha, {'numeric'}, {'scalar','>',0,'<=',1}, mfilename, 'alpha');
validateattributes(iterations, {'numeric'}, {'scalar','integer','>=',0}, mfilename, 'iterations');
[H,W] = size(scoreMap);
if ndims(cube) ~= 3 || size(cube,1) ~= H || size(cube,2) ~= W
    error('cube must be H-by-W-by-B and match scoreMap dimensions.');
end
B = size(cube,3); N = H*W;
X = reshape(double(cube), N, B);
idx = reshape(1:N, H, W);
% Undirected four-neighbor grid edges (each pair represented once).
i = [reshape(idx(:,1:end-1),[],1); reshape(idx(1:end-1,:),[],1)];
j = [reshape(idx(:,2:end),[],1); reshape(idx(2:end,:),[],1)];
% Normalize squared spectral separation by number of spectral bands.
d = sum((X(i,:)-X(j,:)).^2, 2) / B;
scale = median(d(d>0));
if isempty(scale), scale = 1; end
w = exp(-d / (2*scale));
% Add self-transitions so isolated material boundaries remain stable.
A = sparse([i;j;(1:N)'], [j;i;(1:N)'], [w;w;ones(N,1)], N, N);
rowSums = full(sum(A,2));
P = spdiags(1./rowSums, 0, N, N) * A;
% Average-rank transformation is monotone and handles tied scores.
raw = double(scoreMap(:));
[~,~,group] = unique(raw);
counts = accumarray(group, 1);
endRank = cumsum(counts);
midRank = endRank - (counts-1)/2;
s0 = (midRank(group)-0.5) / N;
s = s0;
for k = 1:iterations
    s = alpha*s0 + (1-alpha)*(P*s);
end
refinedMap = reshape(s, H, W);
info = struct('alpha', alpha, 'iterations', iterations, ...
              'spectral_scale', scale, 'num_pixels', N, ...
              'num_bands', B, 'num_undirected_edges', numel(i));
end