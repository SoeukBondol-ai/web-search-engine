const PUFFS = [
  { left: 0, top: 26, width: 44, height: 38 },
  { left: 20, top: 0, width: 54, height: 54 },
  { left: 52, top: 18, width: 44, height: 44 },
] as const;

const PUFF_FILL =
  "radial-gradient(circle at 40% 30%, #fff 0%, #fbfdff 45%, #e6effb 80%, #d3e2f6 100%)";

export function Cloud() {
  return (
    <div
      aria-hidden
      className="relative mx-auto h-16 w-24 animate-bob drop-shadow-[0_16px_22px_rgb(30_60_110/0.2)] motion-reduce:animate-none"
    >
      {PUFFS.map((puff) => (
        <span
          key={puff.left}
          className="absolute rounded-full"
          style={{ ...puff, background: PUFF_FILL }}
        />
      ))}
      <span
        className="absolute rounded-[15px]"
        style={{ left: 14, top: 34, width: 70, height: 30, background: PUFF_FILL }}
      />
    </div>
  );
}
