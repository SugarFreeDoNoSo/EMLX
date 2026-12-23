"""Separate NumPy view creation from calculation. No copies."""
import campaign as c
import rotation as r


def views(x, g):
    h, dx, dh, _, _ = r.rust_total(x, g)
    tx = r.torch.from_numpy
    a, b, d = map(tx, (h, dx, dh))
    return lambda: (tx(x), tx(g)), lambda: (a.numpy(), b.numpy(), d.numpy())


def run():
    r.setup("both")
    for n in r.LENGTHS:
        for dtype in r.TYPES:
            for seed in r.SEEDS:
                x, g = r.inputs(n, dtype, seed)
                left, right = views(x, g)
                assert r.np.shares_memory(left()[0].numpy(), x)
                for pair in c.pairs(left, right, seed):
                    c.emit(n=n, dtype=dtype, seed=seed, phase="views", **pair)


if __name__ == "__main__":
    run()
