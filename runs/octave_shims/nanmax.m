function varargout = nanmax(varargin)
% Octave shim: max already ignores NaN in Octave.
[varargout{1:max(nargout,1)}] = max(varargin{:});
end
