function m = nanmean(x, dim)
% Octave shim (statistics-package function used by the Mena 2017 code).
if nargin < 2, dim = find(size(x) ~= 1, 1); if isempty(dim), dim = 1; end, end
n = sum(~isnan(x), dim); x(isnan(x)) = 0;
m = sum(x, dim) ./ n;
end
