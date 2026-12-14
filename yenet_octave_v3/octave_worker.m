function octave_worker()
  % One noninteractive Octave process. Atomic JSON files, no stdin.
  rpc = getenv('YENET_RPC_DIR');
  assert(isfolder(rpc), 'Missing RPC directory');
  ready = fullfile(rpc, 'ready.json');
  pending = fullfile(rpc, 'request.json');
  response = fullfile(rpc, 'response.json');
  stop = fullfile(rpc, 'stop');
  more off;
  try
    pkg load image;
    root = getenv('YENET_REF_DIR');
    tools = getenv('YENET_TOOL_DIR');
    addpath(tools, '-begin');
    addpath(root, '-begin');
    names = {'WOW', 'S_UNIWARD', 'HILL'};
    for i = 1:numel(names)
      expected = fullfile(root, [names{i} '.m']);
      assert(strcmp(canonicalize_file_name(which(names{i})), canonicalize_file_name(expected)), ['Unexpected source: ' names{i}]);
    end
    assert(strcmp(canonicalize_file_name(which('reference_embed')), canonicalize_file_name(fullfile(tools, 'reference_embed.m'))));
    required = {'padarray','fspecial','imfilter','imresize','imread','imwrite'};
    for i = 1:numel(required)
      assert(~isempty(which(required{i})), ['Missing function: ' required{i}]);
    end
    packages = pkg('list', 'image');
    image_version = packages{1}.version;
    emit(ready, struct('ok', true, 'version', version(), 'image_version', image_version));
  catch err
    emit(ready, struct('ok', false, 'error', err.message));
    return;
  end
  while true
    if exist(stop, 'file'), break; end
    if ~exist(pending, 'file')
      pause(0.01);
      continue;
    end
    id = -1;
    try
      line = fileread(pending);
      delete(pending);
      request = jsondecode(line);
      id = request.id;
      fprintf(stdout, 'Request %d: %s\n', id, request.op);
      fflush(stdout);
      if strcmp(request.op, 'embed')
        actual = reference_embed(request.input, request.output, request.method, request.payload, request.seed);
        emit(response, struct('ok', true, 'id', id, 'actual_bpp', actual));
      elseif strcmp(request.op, 'resize')
        x = imread(request.input);
        assert(isa(x,'uint8') && isequal(size(x),[512 512]), 'Expected 512x512 uint8 grayscale');
        y = imresize(x, [256 256], 'bicubic', 'Antialiasing', true);
        imwrite(y, request.output);
        emit(response, struct('ok', true, 'id', id));
      else
        error('Unknown operation');
      end
    catch err
      detail = err.message;
      for j = 1:numel(err.stack)
        detail = sprintf('%s\n%s:%d', detail, err.stack(j).name, err.stack(j).line);
      end
      emit(response, struct('ok', false, 'id', id, 'error', detail));
    end
  end
end

function emit(path, value)
  tmp = [path '.tmp'];
  fid = fopen(tmp, 'w');
  assert(fid >= 0, ['Cannot open RPC response: ' tmp]);
  unwind_protect
    fprintf(fid, '%s\n', jsonencode(value));
  unwind_protect_cleanup
    fclose(fid);
  end_unwind_protect
  [status, message] = rename(tmp, path);
  assert(status == 0, ['Cannot publish RPC response: ' message]);
end
