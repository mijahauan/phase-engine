"""RadiodSource asks radiod for permanent channels with an explicit LIFETIME 0.

ka9q-radio PR #316 gives a dynamic channel created without a LIFETIME
tag a 20 s default.  RadiodSource sent no tag, so under #316 each
channel would end after 20 s and the health monitor would recreate it
every ~23 s.
"""
from unittest import mock

from phase_engine.sources import radiod_source as rs


def _source():
    src = rs.RadiodSource("test", "test-status.local")
    src._control = mock.Mock()
    src._control.ensure_channel.return_value = mock.Mock(
        ssrc=7, multicast_address="239.1.1.1", port=5004)
    return src


def test_create_channel_sends_lifetime_zero():
    src = _source()
    src.create_channel(10e6)
    assert src._control.ensure_channel.call_args.kwargs["lifetime"] == 0


def test_recovery_recreates_with_lifetime_zero(monkeypatch):
    src = _source()
    src.create_channel(10e6)
    src._last_packet_times[10e6] = 0.0          # silent for ages
    new_control = mock.Mock()

    def ensure(**kw):
        src._capturing = False                  # one recovery pass only
        return mock.Mock(ssrc=7, multicast_address="239.1.1.1", port=5004)

    new_control.ensure_channel.side_effect = ensure
    monkeypatch.setattr(rs, "RadiodControl", mock.Mock(return_value=new_control))
    monkeypatch.setattr(rs.time, "sleep", lambda s: None)
    src._capturing = True
    src._health_monitor_loop()
    assert new_control.ensure_channel.call_args.kwargs["lifetime"] == 0
