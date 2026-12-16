//  Copyright (c) 2026 K S Nithurshen
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>
#include <hpx/thread_support/compiler_annotations.hpp>
#include <hpx/thread_support/thread_enums.hpp>
#include <hpx/thread_support/wrapped_function_traits.hpp>

#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <type_traits>
#endif

namespace hpx::traits {

    ///////////////////////////////////////////////////////////////////////////
    /// \brief The stack size the thread that runs a function of type \a F
    ///        needs.
    ///
    /// By default, it is not known which stack the function needs, and
    /// \a Default is reported. \a Default stays unknown for callers; it is an
    /// extension point for specializations, which pass it on to the function
    /// they wrap.
    ///
    /// \a value is the stack size known from the type of \a F. \a call
    /// returns the stack size of a function object, which specializations for
    /// wrappers forward to the function they wrap, the same way as the ones
    /// of \a get_task_size do.
    ///
    /// A qualified type has the stack size of the unqualified one. As for
    /// \a get_task_size, a function or wrapper specializes the trait for its
    /// unqualified type only; a specialization that also matches qualified
    /// types would be ambiguous with the one that forwards them.
    ///
    /// \tparam F       The type of the function.
    /// \tparam Default The stack size reported for a function that has none.
    /// \tparam Enable  Allows specializations to be constrained.
    HPX_CXX_CORE_EXPORT template <typename F,
        threads::thread_stacksize Default = threads::thread_stacksize::unknown,
        typename Enable = void>
    struct get_stack_size
    {
        static constexpr threads::thread_stacksize value = Default;

        [[nodiscard]] static constexpr threads::thread_stacksize call(
            F const& /*f*/) noexcept
        {
            return value;
        }
    };

    // A qualified function has the stack size of the unqualified one.
    template <typename F, threads::thread_stacksize Default>
        requires(!std::is_same_v<F, std::remove_cvref_t<F>>)
    struct get_stack_size<F, Default>
      : get_stack_size<std::remove_cvref_t<F>, Default>
    {
    };

    // A wrapper of a function (see wrapped_function_traits) has the stack size
    // of the function it wraps.
    template <typename F, threads::thread_stacksize Default>
        requires(wrapping_function<F>)
    struct get_stack_size<F, Default>
    {
        static constexpr threads::thread_stacksize value =
            get_stack_size<wrapped_function_t<F>, Default>::value;

        [[nodiscard]] static constexpr threads::thread_stacksize call(
            F const& f) noexcept
        {
            return get_stack_size<wrapped_function_t<F>, Default>::call(
                unwrap_function(f));
        }
    };

    /// \brief The stack size known from the type \a F, see \a get_stack_size.
    ///
    /// \tparam F       The type of the function.
    /// \tparam Default The stack size reported for a function that has none.
    HPX_CXX_CORE_EXPORT template <typename F,
        threads::thread_stacksize Default = threads::thread_stacksize::unknown>
    inline constexpr threads::thread_stacksize get_stack_size_v =
        get_stack_size<F, Default>::value;

    namespace detail {

        // The stack size given for a thread that runs an F without a stack
        // size of its own, called with arguments of the types Args: no stack
        // if the compiler proved that the call never suspends (see
        // HPX_COMPILER_ANNOTATIONS in compiler_annotations.hpp) and the given
        // stack size is the default one. A thread without a stack runs on
        // the stack of its worker, which is larger than a small stack; a
        // larger stack size was asked for on purpose and is kept.
        HPX_CXX_CORE_EXPORT template <typename F, typename... Args>
        [[nodiscard]] constexpr threads::thread_stacksize
        with_compiler_stack_size(threads::thread_stacksize const given) noexcept
        {
#if defined(HPX_HAVE_COMPILER_ANNOTATIONS)
            if (!std::is_constant_evaluated() &&
                (given == threads::thread_stacksize::unknown ||
                    given == threads::thread_stacksize::default_) &&
                compiler_never_suspends<std::remove_cvref_t<F>, Args...>())
            {
                return threads::thread_stacksize::nostack;
            }
#endif
            return given;
        }
    }    // namespace detail
}    // namespace hpx::traits
