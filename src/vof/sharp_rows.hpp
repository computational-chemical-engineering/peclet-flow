/// @file
/// @brief flow -- the momentum rows a sharp viscous interface touches, compacted per component, and
/// the split of a row kernel over them.
///
/// `SharpFaceProps` (vof/sharp_viscous.hpp) differs from the averaged `VarFaceProps` only on the
/// rows with a band face, a few per cent of the block. Run over the whole grid it costs a device
/// far more than that share: with x-normal interfaces every warp holds a band face, and the owner
/// set of §5.8 needs 124-168 registers and a stack. A row kernel therefore makes two launches: the
/// rows without a band face with the averaged face props, and the compacted others with the sharp
/// ones. Each row is computed whole, by one launch, in the kernel's own order of operations.
#ifndef PECLET_FLOW_VOF_SHARP_ROWS_HPP
#define PECLET_FLOW_VOF_SHARP_ROWS_HPP

#include <cstdint>
#include <Kokkos_Core.hpp>

#include "mac_cutcell.hpp"
#include "vof/sharp_viscous.hpp"

namespace peclet::flow::vof {

/// Three list lengths, one per component (a scan value).
struct SvRowCounts {
  long n[3] = {0, 0, 0};
  KOKKOS_INLINE_FUNCTION SvRowCounts& operator+=(const SvRowCounts& o) {
    n[0] += o.n[0];
    n[1] += o.n[1];
    n[2] += o.n[2];
    return *this;
  }
};

/// The u_c rows with a band face, per component c: a row i on whose six faces some cell that
/// `SharpFaceProps::beta` tests -- i and i − s_c, and both shifted by ±s_a, a ≠ c -- is
/// interfacial. On every other row β, idiag and μ* are `VarFaceProps`' own (the same calls), in
/// both roles.
struct SharpRows {
  SvByte flag;             ///< bit c: row i of component c has a band face (1 B/cell)
  SvList rows[3];          ///< those rows of component c, linear order (8 B/cell each) ...
  SvRowCounts count;       ///< ... and their number
  long st[3] = {1, 0, 0};  ///< solver block strides

  void allocate(std::size_t n) {
    CCExec space;
    flag = SvByte(
        Kokkos::view_alloc(space, "peclet::flow::sharp_row_flag", Kokkos::WithoutInitializing), n);
    for (SvList& r : rows)
      r = SvList(Kokkos::view_alloc(space, "peclet::flow::sharp_rows", Kokkos::WithoutInitializing),
                 n);
  }

  /// From the band classes of `g`. `list[0, nl)` is `sharpRhsCompact`'s worklist, which holds every
  /// cell with an interfacial cell in its 3×3×3 block, hence every row looked for.
  void build(const SharpGeom& g, SvList list, long nl) {
    CCExec space;
    for (int a = 0; a < 3; ++a)
      st[a] = g.st[a];
    count = SvRowCounts{};
    Kokkos::deep_copy(space, flag, std::uint8_t(0));
    if (nl <= 0)
      return;
    const SvByteConst cls = g.cls;
    const SvByte fl = flag;
    const long s0 = st[0], s1 = st[1], s2 = st[2];
    const SvList r0 = rows[0], r1 = rows[1], r2 = rows[2];
    Kokkos::parallel_scan(
        "peclet::flow::vof::sharp_row_compact", Kokkos::RangePolicy<CCExec>(space, 0, nl),
        KOKKOS_LAMBDA(const long r, SvRowCounts& upd, const bool final) {
          const long i = list(r), s[3] = {s0, s1, s2};
          const SvList to[3] = {r0, r1, r2};
          // cell j or one of its neighbours j ± s_a, a ≠ c, is interfacial (kSvNone is 0)
          const auto cross = [&](long j, int c) {
            const long sa = s[(c == 0) ? 1 : 0], sb = s[(c == 2) ? 1 : 2];
            return (cls(j) | cls(j - sa) | cls(j + sa) | cls(j - sb) | cls(j + sb)) != kSvNone;
          };
          int bits = 0;
          for (int c = 0; c < 3; ++c) {
            if (!(cross(i, c) || cross(i - s[c], c)))
              continue;
            bits |= 1 << c;
            if (final)
              to[c](upd.n[c]) = i;
            ++upd.n[c];
          }
          if (final)
            fl(i) = (std::uint8_t)bits;
        },
        count);
  }

  /// Calls `kernel(faceProps, cells)` for the component-fp.c rows without a band face, with the
  /// averaged `fp.base`, then for the others, with `fp`: together every row of the kernel's box
  /// exactly once.
  template <class Kernel>
  void split(const SharpFaceProps& fp, Kernel&& kernel) const {
    kernel(fp.base, UnflaggedCells{flag, 1 << fp.c, st[1], st[2]});
    kernel(fp, ListedCells{rows[fp.c], count.n[fp.c], st[1], st[2]});
  }
};

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_SHARP_ROWS_HPP
