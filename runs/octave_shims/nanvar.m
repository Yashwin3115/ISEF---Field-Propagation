function v = nanvar(x, w, dim)
% Octave shim (statistics-package function used by the Mena 2017 code):
% variance ignoring NaN, normalised by n-1 (w = 0 or omitted) or n (w = 1).
if nargin < 2 || isempty(w), w = 0; end
if nargin < 3, dim = find(size(x) ~= 1, 1); if isempty(dim), dim = 1; end, end
n = sum(~isnan(x), dim);
m = nanmean(x, dim);
d = x - m; d(isnan(d)) = 0;
v = sum(d .^ 2, dim) ./ max(n - (w == 0), 1);
end
