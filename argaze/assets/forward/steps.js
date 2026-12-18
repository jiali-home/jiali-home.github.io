const forwardSteps = [
  [
    "Encode the current frame",
    "The visual encoder turns the new frame into a grid of tokens."
  ],
  [
    "Read visual memory",
    "Use cached tokens from recent frames, each tagged with its position in time."
  ],
  [
    "Turn past predictions into a bias",
    "Earlier heatmaps give more weight to regions the wearer likely looked at."
  ],
  [
    "Mix spatial queries",
    "Self-attention lets the learned queries exchange information across locations."
  ],
  [
    "Retrieve relevant history",
    "Queries attend to cached tokens, guided by the bias from past heatmaps."
  ],
  [
    "Check the current frame",
    "Queries attend to the new frame without a direct gaze bias, so they can adjust after a shift."
  ],
  [
    "Refine the queries",
    "A feed-forward network updates each query. Each decoder layer repeats steps 4\u20137."
  ],
  [
    "Predict the gaze heatmap",
    "After the last decoder layer, the reconstruction head maps queries to a heatmap."
  ],
  [
    "Update memory",
    "Store the new tokens and heatmap for the next frame. Drop the oldest pair when full."
  ]
]
