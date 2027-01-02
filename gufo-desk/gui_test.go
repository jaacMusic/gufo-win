//go:build windows

package main

import "testing"

func TestLayoutContentResponsive(t *testing.T) {
	sc = 1
	one := layoutContent(1060, 740)
	if len(one.cards) != 5 {
		t.Fatalf("expected 5 cards, got %d", len(one.cards))
	}
	if one.cards[1].t != one.cards[0].t {
		t.Fatalf("expected one row at design width")
	}
	if one.body.t != 248 {
		t.Fatalf("expected design body top 248, got %d", one.body.t)
	}

	narrow := layoutContent(820, 900)
	if len(narrow.cards) != 5 {
		t.Fatalf("expected 5 cards, got %d", len(narrow.cards))
	}
	if narrow.cards[3].t == narrow.cards[0].t {
		t.Fatalf("expected cards to wrap at narrow width")
	}
	for _, c := range narrow.cards {
		if c.r > 820-24 {
			t.Fatalf("card exceeds content area: %+v", c)
		}
	}

	wide := layoutContent(1600, 900)
	if wide.cards[1].t != wide.cards[0].t {
		t.Fatalf("expected one row at wide width")
	}
}
