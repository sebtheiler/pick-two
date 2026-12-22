function CodeBlock(block)
  if block.identifier ~= "" then
    return {pandoc.Para({pandoc.Code("<<" .. block.identifier .. ">>=")}), block}
  end
end
