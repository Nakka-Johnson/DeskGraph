"""Price a request with the core and stamp the lineage that reproduces it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from deskgraph.api.lineage import EngineInfo, Lineage
from deskgraph.api.schemas import GreeksOut, PriceRequest, PriceResult
from deskgraph.core import black_scholes as bs
from deskgraph.core import monte_carlo as mc
from deskgraph.core.greeks import bump_greeks
from deskgraph.core.instruments import European


@dataclass(frozen=True, slots=True)
class Priced:
    """A result plus the randomness that produced it (None for closed form)."""

    result: PriceResult
    seed: int | None
    n_paths: int | None


def price(request: PriceRequest) -> Priced:
    """Black-Scholes for Europeans (closed-form greeks), Monte Carlo otherwise.

    With ``greeks`` on Monte Carlo, the price comes from the base revaluation of
    ``bump_greeks``, which uses the same seed and paths as a plain Monte Carlo
    price, so asking for greeks never changes the price.
    """
    instrument = request.instrument.to_core()
    market = request.market.to_core()
    method = request.resolved_method()

    if method == "black_scholes":
        if not isinstance(instrument, European):  # PriceRequest validation prevents this
            raise TypeError(f"black_scholes needs a European, got {type(instrument).__name__}")
        greeks = GreeksOut.from_core(bs.greeks(instrument, market)) if request.greeks else None
        result = PriceResult(
            method=method, price=bs.price(instrument, market), std_error=None, greeks=greeks
        )
        return Priced(result=result, seed=None, n_paths=None)

    config = request.mc.to_core()
    if request.greeks:
        bumped = bump_greeks(instrument, market, config)
        result = PriceResult(
            method=method,
            price=bumped.price.price,
            std_error=bumped.price.std_error,
            greeks=GreeksOut.from_core(bumped.value),
            greeks_std_error=GreeksOut.from_core(bumped.std_error),
        )
    else:
        estimate = mc.price(instrument, market, config)
        result = PriceResult(method=method, price=estimate.price, std_error=estimate.std_error)
    return Priced(result=result, seed=config.seed, n_paths=config.n_paths)


def lineage_for(
    priced: Priced, request: PriceRequest, engine: EngineInfo, *, request_id: str, at: datetime
) -> Lineage:
    return Lineage(
        snapshot_id=request.market.to_core().snapshot_id,
        engine_version=engine.engine_version,
        git_sha=engine.git_sha,
        method=priced.result.method,
        seed=priced.seed,
        n_paths=priced.n_paths,
        created_at=at,
        request_id=request_id,
    )
