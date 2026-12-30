## Decisions
Use (batch, channel, time) in C order. Flatten only adjacent leading axes and pass borrowed contiguous buffers once per operation. Preserve the scalar recurrence and reverse kernel. Reject implicit copies and broadcasting. Share tau and omega, summing parameter derivatives in FP64 in batch-major then channel order. Allow empty time and require positive stream counts. Keep the existing top-level exports unchanged.

## Sequence
Validate M11 against M4 and M3. Review M7 deviations, then implement protocol T in M10 before packaging. GPU, language modeling and sponsorship are independent of the CPU release.
