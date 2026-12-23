//  Copyright (c) 2026 Dev10-sys
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Task sizes and stack sizes that the compiler derives from the code of a
// function. A program compiled by Clang with a pass plugin that answers the
// queries below defines HPX_COMPILER_ANNOTATIONS. The functions it runs without
// a size or a time of their own then get the run time the compiler estimates
// for them (see traits::detail::with_compiler_task_time), and the threads of
// functions proven never to suspend no stack (see
// traits::detail::with_compiler_stack_size). Such plugins can only be loaded by
// a Clang that uses the GNU or Apple ABI, not by clang-cl. The macro has no
// effect on a program that imports HPX as C++ modules: they are compiled
// without it.

#pragma once

#include <hpx/config.hpp>

#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <functional>
#include <memory>
#include <type_traits>
#endif

#if defined(HPX_COMPILER_ANNOTATIONS) && defined(__clang__) &&                 \
    !defined(_MSC_VER)
#define HPX_HAVE_COMPILER_ANNOTATIONS

// The queries the plugin replaces by its answers about the given probe: the
// run time of one call in picoseconds, zero if there is no estimate, and
// whether a call never suspends, 1 if that is proven. These definitions are
// what runs if the plugin is not loaded. They are weak so that the optimizer
// can't look into them and fold the queries before the plugin sees them.
extern "C" __attribute__((weak)) std::int64_t hpx_task_time_ps_v1(
    void (*)()) noexcept
{
    return 0;
}

extern "C" __attribute__((weak)) int hpx_task_never_suspends_v1(
    void (*)()) noexcept
{
    return 0;
}
#endif

namespace hpx::traits::detail {

    // Stands for an argument that is a variable of type T of the caller, such
    // as the index of a loop: f is called with an lvalue, but its value isn't
    // loaded from memory as that of a T& is.
    template <typename T>
    struct local_variable
    {
    };

    // The type of the probe's parameter for an argument, and of the expression
    // f is called with
    template <typename Arg>
    struct probe_argument
    {
        using parameter_type = Arg;
        using type = Arg;
    };

    template <typename T>
    struct probe_argument<local_variable<T>>
    {
        using parameter_type = T;
        using type = T&;
    };

    // What the compiler looks at: one call of f with arguments of the types
    // Args. It returns the result, so that the optimizer keeps the work that
    // produces it. It is never called.
    template <typename F, typename... Args>
    decltype(auto) task_time_probe(
        F f, typename probe_argument<Args>::parameter_type... args)
    {
        return std::invoke(HPX_FORWARD(F, f),
            static_cast<typename probe_argument<Args>::type&&>(args)...);
    }

    // The query is called with the address of its probe in the same
    // function, so that the plugin finds the probe at every optimization
    // level.

    // The run time in picoseconds the compiler estimated for a call of an F
    // with arguments of the types Args, zero if there is none.
    template <typename F, typename... Args>
    [[nodiscard]] std::int64_t compiler_task_time_ps_for() noexcept
    {
#if defined(HPX_HAVE_COMPILER_ANNOTATIONS)
        if constexpr (std::is_invocable_v<F&,
                          typename probe_argument<Args>::type...>)
        {
            return hpx_task_time_ps_v1(
                reinterpret_cast<void (*)()>(&task_time_probe<F&, Args...>));
        }
        else if constexpr (std::is_invocable_v<F const&,
                               typename probe_argument<Args>::type...>)
        {
            return hpx_task_time_ps_v1(reinterpret_cast<void (*)()>(
                &task_time_probe<F const&, Args...>));
        }
        else
#endif
        {
            return 0;
        }
    }

    // The parameters of the only call operator of F, for a function that is
    // asked about without the types of the arguments. Overloaded and generic
    // call operators have none, so that they are never instantiated here.
    template <typename... Params>
    struct call_parameter_list
    {
    };

    template <typename F>
    struct call_operator_parameters
    {
    };

    template <typename R, typename... Ps>
    struct call_operator_parameters<R (*)(Ps...)>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename... Ps>
    struct call_operator_parameters<R (*)(Ps...) noexcept>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...)>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) noexcept>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) const>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) const noexcept>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) &>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) & noexcept>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) const&>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename R, typename C, typename... Ps>
    struct call_operator_parameters<R (C::*)(Ps...) const & noexcept>
    {
        using type = call_parameter_list<Ps...>;
    };

    template <typename F>
        requires(std::is_class_v<F> && requires { &F::operator(); })
    struct call_operator_parameters<F>
      : call_operator_parameters<decltype(&F::operator())>
    {
    };

    template <typename F, typename List>
    struct compiler_answers;

    template <typename F, typename... Ps>
    struct compiler_answers<F, call_parameter_list<Ps...>>
    {
        [[nodiscard]] static std::int64_t task_time_ps() noexcept
        {
            return compiler_task_time_ps_for<F, Ps...>();
        }
    };

    // The run time in picoseconds the compiler estimated for a call of an F
    // with arguments of the types Args or, if none are given, with the
    // parameters of its only call operator. Zero if there is none.
    template <typename F, typename... Args>
    [[nodiscard]] std::int64_t compiler_task_time_ps() noexcept
    {
        if constexpr (sizeof...(Args) != 0)
        {
            return compiler_task_time_ps_for<F, Args...>();
        }
        else if constexpr (requires {
                               typename call_operator_parameters<F>::type;
                           })
        {
            return compiler_answers<F,
                typename call_operator_parameters<F>::type>::task_time_ps();
        }
        else
        {
            return 0;
        }
    }

    // Destroys an argument of a thread. An argument given by reference isn't
    // the thread's to destroy.
    template <typename Arg>
    void destroy_argument(std::remove_reference_t<Arg>* arg)
    {
        if constexpr (!std::is_reference_v<Arg>)
        {
            std::destroy_at(arg);
        }
    }

    // All that a thread does with an F and the arguments it was created with
    // (see thread_function_nullary): it calls f as an rvalue and destroys f
    // and the arguments. A destructor can suspend as well as the call can. It
    // is never called.
    template <typename F, typename... Args>
    void never_suspends_probe(F* f, std::remove_reference_t<Args>*... args)
    {
        std::invoke(HPX_MOVE(*f), static_cast<Args&&>(*args)...);
        std::destroy_at(f);
        (destroy_argument<Args>(args), ...);
    }

    // Whether the compiler proved that a thread that runs an F with arguments
    // of the types Args never suspends. Without the arguments it isn't known
    // what the thread runs, so an F that takes some isn't asked about.
    template <typename F, typename... Args>
    [[nodiscard]] bool compiler_never_suspends() noexcept
    {
#if defined(HPX_HAVE_COMPILER_ANNOTATIONS)
        if constexpr (std::is_invocable_v<F&&, Args&&...>)
        {
            return hpx_task_never_suspends_v1(reinterpret_cast<void (*)()>(
                       &never_suspends_probe<F, Args...>)) != 0;
        }
        else
#endif
        {
            return false;
        }
    }
}    // namespace hpx::traits::detail
