#ifndef ESBMC_CLANG_C_FRONTEND_CLANG_C_BASE_LAYOUT_H
#define ESBMC_CLANG_C_FRONTEND_CLANG_C_BASE_LAYOUT_H

#include <string_view>
#include <util/arith/mp_arith.h>
#include <util/irep/std_types.h>
#include <util/symtab/namespace.h>

/// Displacement of \p base_id's subobject inside \p derived, in bytes, under
/// whichever layout ESBMC gave the class. False when neither layout places the
/// base at a single fixed displacement -- a virtual base shared by two sibling
/// bases has none.
///
/// The one oracle for this question. Shared rather than file-local because the
/// IREP2 adjust pass needs the same answer, and taking the offset from anywhere
/// else is the mistake scope-clang-c-irep2.md \#3894 records
/// (docs/roadmap/scope-clang-cpp-irep2.md \S3.12).
bool base_displacement(
  const namespacet &ns,
  const typet &derived,
  const irep_idt &base_id,
  BigInt &offset);

/// Address of the shared virtual base \p base_id (of type \p base_t) seen from
/// the object \p object, whose class stores it through "@vbaseoff@" offsets:
/// the subobject's address plus the offset the complete object's constructor
/// stored. With \p storage_fallback, an offset of zero -- an object no
/// constructor ran on -- selects the storage held in \p object itself; that
/// names \p object three times, so a side-effecting operand cannot use it.
exprt vbase_address(
  const exprt &object,
  std::string_view base_id,
  const typet &base_t,
  bool storage_fallback);

/// Whether \p type is, or holds by value, a class whose virtual bases are
/// stored through "@vbaseoff@" components. Its ESBMC layout then differs from
/// clang's, so clang's sizeof does not describe the object ESBMC allocates.
bool has_vbase_offset_layout(const namespacet &ns, const typet &type);

#endif
