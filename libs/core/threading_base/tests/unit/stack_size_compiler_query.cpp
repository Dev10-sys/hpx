//  Copyright (c) 2026 Dev10-sys
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Stands for the compiler's pass plugin in stack_size_compiler.cpp: it proves
// of every function that it never suspends. The query the HPX headers define,
// which proves nothing, is weak, so that the linker takes this one.

#if defined(__clang__) && !defined(_MSC_VER)
extern "C" int hpx_task_never_suspends_v1(void (*)()) noexcept
{
    return 1;
}
#endif
