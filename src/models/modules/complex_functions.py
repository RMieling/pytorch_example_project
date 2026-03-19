r"""Functional interface"""

"https://github.com/soumickmj/pytorch-complex/tree/main"

import warnings
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import ParameterList

# from torch._C import _infer_size, _add_docstr
# from torch.nn import _reduction as _Reduction
# from torch.nn.modules import utils
# from torch.nn.modules.utils import _single, _pair, _triple, _list_with_default
# from torch.nn import grad  # noqa: F401
# from torch import _VF
# from torch._jit_internal import boolean_dispatch, List, Optional, _overload, Tuple
# from torch.overrides import has_torch_function, handle_torch_function
# from torch._torch_docs import reproducibility_notes, tf32_notes

Tensor = torch.Tensor

# Activations

# def crelu(input: Tensor, inplace: bool = False) -> Tensor:
#     '''
#     Eq.(4)
#     https://arxiv.org/pdf/1705.09792.pdf
#     '''
#     if input.is_complex():
#         return torch.view_as_complex(torch.stack((F.relu(input.real), F.relu(input.imag)),dim=-1))
#     else:
#         return F.relu(input, inplace=inplace)

# def zrelu(input: Tensor, inplace: bool = False) -> Tensor:
#     '''
#     Guberman ReLU:
#     Nitzan Guberman. On complex valued convolutional neural networks. arXiv preprint arXiv:1602.09046, 2016
#     Eq.(5)
#     https://arxiv.org/pdf/1705.09792.pdf
#     '''
#     if input.is_complex():
#         return input * ((0 < input.angle()) * (input.angle() < math.pi/2)).float()
#     else:
#         return F.relu(input, inplace=inplace)

# def modrelu(input: Tensor, bias: Tensor, inplace: bool = False) -> Tensor:
#     '''
#     Martin Arjovsky, Amar Shah, and Yoshua Bengio. Unitary evolution recurrent neural networks. arXiv preprint arXiv:1511.06464, 2015.
#     Notice that |z| (z.magnitude) is always positive, so if b > 0  then |z| + b > = 0 always.
#     In order to have any non-linearity effect, b must be smaller than 0 (b<0).
#     Update: The implementation has been updated following: \\operatorname{ReLU}(|z|+b) \\frac{z}{|z|}
#     '''
#     if input.is_complex():
#         z_mag = torch.abs(input)
#         return F.relu(z_mag + bias) * (input / z_mag)
#     else:
#         return F.relu(input, inplace=inplace)

# def cmodrelu(input: Tensor, threshold: int, inplace: bool = False):
#     r"""Compute the Complex modulus relu of the complex tensor in re-im pair.
#     As proposed in : https://arxiv.org/pdf/1802.08026.pdf
#     Source: https://github.com/ivannz/cplxmodule"""
#     if input.is_complex():
#         modulus = torch.clamp(torch.abs(input), min=1e-5)
#         _tmp_newshape = (1,len(threshold)) + (1,)*len(input.shape[2:])
#         return input * F.relu(1. - threshold.view(_tmp_newshape) / modulus)
#     else:
#         return F.relu(input, inplace=inplace)

# def softmax(input, dim=None, _stacklevel=3, dtype=None):
#     '''
#     Complex-valued Neural Networks with Non-parametric Activation Functions
#     (Eq. 36)
#     https://arxiv.org/pdf/1802.08026.pdf
#     '''
#     if input.is_complex():
#         return F.softmax(torch.abs(input), dim=dim, _stacklevel=_stacklevel, dtype=dtype)
#     else:
#         return F.softmax(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)

# def tanh(input: Tensor):
#     if input.is_complex():
#         a, b = input.real, input.imag
#         denominator = torch.cosh(2*a) + torch.cos(2*b)
#         real = torch.sinh(2 * a) / denominator
#         imag = torch.sin(2 * a) / denominator
#         return torch.view_as_complex(torch.stack((real, imag),dim=-1))
#     else:
#         return F.tanh(input)
    
# def hirose(input: Tensor, m_sqaure: float = 1):
#     '''
#     A. Hirose. Complex-valued neural networks: Advances and applications. John Wiley & Sons, 2013. 
#     and
#     Wolter and Yao. Complex Gated Recurrent Neural Networks. NeurIPS 2018. (Eq. 5) https://papers.nips.cc/paper_files/paper/2018/file/652cf38361a209088302ba2b8b7f51e0-Paper.pdf
#     '''
#     mag_input = torch.abs(input)
#     return F.tanh(mag_input/m_sqaure) * (input / mag_input)

# def modsigmoid(input: Tensor, alpha: float = 0.5):
#     '''
#     Wolter and Yao. Complex Gated Recurrent Neural Networks. NeurIPS 2018. (Eq. 13) https://papers.nips.cc/paper_files/paper/2018/file/652cf38361a209088302ba2b8b7f51e0-Paper.pdf
#     and
#     Xie et al. Complex Recurrent Variational Autoencoder with Application to Speech Enhancement. 2023. arXiv:2204.02195v2
#     '''
#     return torch.sigmoid(alpha * input.real + (1 - alpha) * input.imag)

# def sigmoid(input: Tensor):
#     if input.is_complex():
#         a, b = input.real, input.imag
#         denominator = 1 + 2 * torch.exp(-a) * torch.cos(b) + torch.exp(-2 * a)
#         real = 1 + torch.exp(-a) * torch.cos(b) / denominator
#         imag = torch.exp(-a) * torch.sin(b) / denominator
#         return torch.view_as_complex(torch.stack((real, imag),dim=-1))
#     else:
#         return F.sigmoid(input)



"""
https://github.com/ivannz/cplxmodule/blob/master/cplxmodule/nn/modules/batchnorm.py

"""


import torch
from torch.nn import init
from functools import lru_cache, wraps

import src.models.modules.cplx as cplx
from src.models.modules.cplx import Cplx, CplxToCplx, BaseCplxToReal

class CplxModReLU(CplxToCplx):
    r"""Applies soft thresholding to the complex modulus:
    $$
        F
        \colon \mathbb{C} \to \mathbb{C}
        \colon z \mapsto (\lvert z \rvert - \tau)_+
                         \tfrac{z}{\lvert z \rvert}
        \,, $$
    with $\tau \in \mathbb{R}$. The if threshold=None then it
    becomes a learnable parameter.
    """

    def __init__(self, threshold=0.5):
        super().__init__()
        if not isinstance(threshold, float):
            threshold = torch.nn.Parameter(torch.rand(1) * 0.25)
        self.threshold = threshold

    def forward(self, input):
        return cplx.modrelu(input, self.threshold)


class CplxAdaptiveModReLU(CplxToCplx):
    r"""Applies soft thresholding to the complex modulus:
    $$
        F
        \colon \mathbb{C}^d \to \mathbb{C}^d
        \colon z \mapsto (\lvert z_j \rvert - \tau_j)_+
                        \tfrac{z_j}{\lvert z_j \rvert}
        \,, $$
    with $\tau_j \in \mathbb{R}$ being the $j$-th learnable threshold. Torch's
    broadcasting rules apply and the passed dimensions must conform with the
    upstream input. `CplxChanneledModReLU(1)` learns a common threshold for all
    features of the $d$-dim complex vector, and `CplxChanneledModReLU(d)` lets
    each dimension have its own threshold.
    """

    def __init__(self, *dim):
        super().__init__()
        self.dim = dim if dim else (1,)
        self.threshold = torch.nn.Parameter(torch.randn(*self.dim) * 0.02)

    def forward(self, input):
        return cplx.modrelu(input, self.threshold)

    def __repr__(self):
        body = repr(self.dim)[1:-1] if len(self.dim) > 1 else repr(self.dim[0])
        return f"{self.__class__.__name__}({body})"


class CplxModulus(BaseCplxToReal):
    def forward(self, input):
        return abs(input)


class CplxAngle(BaseCplxToReal):
    def forward(self, input):
        return input.angle

def whiten2x2(
    tensor,
    training=True,
    running_mean=None,
    running_cov=None,
    momentum=0.1,
    nugget=1e-5,
):
    r"""Solve R M R = I for R and a given 2x2 matrix M = [[a, b], [c, d]].

    Arguments
    ---------
    tensor : torch.tensor
        The input data expected to be at least 3d, with shape [2, B, F, ...],
        where `B` is the batch dimension, `F` -- the channels/features,
        `...` -- the spatial dimensions (if present). The leading dimension
        `2` represents real and imaginary components (stacked).

    training : bool, default=True
        Determines whether to update running feature statistics, if they are
        provided, or use them instead of batch computed statistics. If `False`
        then `running_mean` and `running_cov` MUST be provided.

    running_mean : torch.tensor, or None
        The tensor with running mean statistics having shape [2, F]. Ignored
        if explicitly `None`.

    running_cov : torch.tensor, or None
        The tensor with running real-imaginary covariance statistics having
        shape [2, 2, F]. Ignored if explicitly `None`.

    momentum : float, default=0.1
        The weight in the exponential moving average used to keep track of the
        running feature statistics.

    nugget : float, default=1e-05
        The ridge coefficient to stabilise the estimate of the real-imaginary
        covariance.

    Details
    -------
    Using (tril) L L^T = V seems to 'favour' the first dimension (re), so
    Trabelsi et al. (2018) used explicit 2x2 root of M: such R that M = RR.

    For M = [[a, b], [c, d]] we have the following facts:
        (1) inv M = \frac1{ad - bc} [[d, -b], [-c, a]]
        (2) \sqrt{M} = \frac1{t} [[a + s, b], [c, d + s]]
            for s = \sqrt{ad - bc}, t = \sqrt{a + d + 2 s}
            det \sqrt{M} = t^{-2} (ad + s(d + a) + s^2 - bc) = s

    Therefore `inv \sqrt{M} = [[p, q], [r, s]]`, where
        [[p, q], [r, s]] = \frac1{t s} [[d + s, -b], [-c, a + s]]
    """
    # assume tensor is 2 x B x F x ...
    assert tensor.dim() >= 3

    # tail shape for broadcasting ? x 1 x F x [*1]
    tail = 1, tensor.shape[2], *([1] * (tensor.dim() - 3))
    axes = 1, *range(3, tensor.dim())

    # 1. compute batch mean [2 x F] and center the batch
    if training or running_mean is None:
        mean = tensor.mean(dim=axes)
        if running_mean is not None:
            running_mean += momentum * (mean.data - running_mean)

    else:
        mean = running_mean

    tensor = tensor - mean.reshape(2, *tail)

    # 2. per feature real-imaginary 2x2 covariance matrix
    # running_cov = torch.eye(2,  2).unsqueeze(-1).repeat(1, 1, tensor.shape[2])
    if training or running_cov is None:
        # stabilize by a small ridge
        var = (tensor * tensor).mean(dim=axes) + nugget
        cov_uu, cov_vv = var[0], var[1]

        # has to mul-mean here anyway (naïve) : reduction axes shifted left.
        cov_vu = cov_uv = (tensor[0] * tensor[1]).mean([a - 1 for a in axes])
        if running_cov is not None:
            cov = torch.stack(
                [
                    cov_uu.data,
                    cov_uv.data,
                    cov_vu.data,
                    cov_vv.data,
                ],
                dim=0,
            ).reshape(2, 2, -1)
            running_cov += momentum * (cov - running_cov)

    else:
        cov_uu, cov_uv, cov_vu, cov_vv = running_cov.reshape(4, -1)

    # 3. get R = [[p, q], [r, s]], with E R c c^T R^T = R M R = I
    # (unsure if intentional, but the inv-root in Trabelsi et al. (2018) uses
    # numpy `np.sqrt` instead of `K.sqrt` so grads are not passed through
    # properly, i.e. constants, [complex_standardization](bn.py#L56-57).
    sqrdet = torch.sqrt(cov_uu * cov_vv - cov_uv * cov_vu)
    # torch.det uses svd, so may yield -ve machine zero

    denom = sqrdet * torch.sqrt(cov_uu + 2 * sqrdet + cov_vv)
    p, q = (cov_vv + sqrdet) / denom, -cov_uv / denom
    r, s = -cov_vu / denom, (cov_uu + sqrdet) / denom

    # 4. apply Q to x (manually)
    out = torch.stack(
        [
            tensor[0] * p.reshape(tail) + tensor[1] * r.reshape(tail),
            tensor[0] * q.reshape(tail) + tensor[1] * s.reshape(tail),
        ],
        dim=0,
    )
    return out  # , torch.cat([p, q, r, s], dim=0).reshape(2, 2, -1)


def whitendxd(
    tensor,
    training=True,
    running_mean=None,
    running_cov=None,
    momentum=0.1,
    nugget=1e-5,
):
    """Jointly whiten features in tensors [P x B x F x ...]: take dim-P vectors
    and whiten individually for each F over [B x ...].

    Details
    -------
    Computes the mean along all axes but `F` and `P`, then gets `F` biased
    estimates of the covariance between `P`. The covariances are regularized
    by a `nugget` and then their batched Cholesky decomposition is used in
    triangular solve to do the whitening.

    Warning
    -------
    `torch.triangular_solve` uses MAGMA which seems to have issues with batch
    sizes altogether exceeding 100k vectors.

    Please refer to this thread:
    https://github.com/pytorch/pytorch/issues/24403#issuecomment-521655390
    """
    assert tensor.dim() >= 3

    # compute reduction axes and broadcast shape (tail) P x 1 x F x ...
    axes, d = (1, *range(3, tensor.dim())), tensor.shape[0]
    shape = 1, tensor.shape[2], *([1] * (tensor.dim() - 3))

    # get feature mean and covariance
    if training or running_mean is None:
        mean = tensor.mean(dim=axes)
        if running_mean is not None:
            running_mean += momentum * (mean.data - running_mean)
    else:
        mean = running_mean
    tensor = tensor - mean.reshape(d, *shape)

    if training or running_cov is None:
        # P x B x F x ... -> F x P x [B x ...]
        perm = tensor.permute(2, 0, *axes).flatten(2, -1)
        cov = torch.matmul(perm, perm.transpose(-1, -2)) / perm.shape[-1]
        if running_cov is not None:
            running_cov += momentum * (cov.data.permute(1, 2, 0) - running_cov)

    else:
        cov = running_cov.permute(2, 0, 1)

    # invert Cholesky decomposition.
    eye = nugget * torch.eye(d, device=cov.device, dtype=cov.dtype).unsqueeze(0)
    ell = torch.cholesky(cov + eye, upper=True)
    soln = torch.triangular_solve(
        tensor.unsqueeze(-1).permute(*range(1, tensor.dim()), 0, -1),
        ell.reshape(*shape, d, d),
    )

    soln = soln.solution.squeeze(-1)
    return torch.stack(torch.unbind(soln, dim=-1), dim=0)


def cplx_batch_norm(
    input,
    running_mean,
    running_var,
    weight=None,
    bias=None,
    training=True,
    momentum=0.1,
    eps=1e-05,
):
    """Applies complex-valued Batch Normalization as described in
    (Trabelsi et al., 2018) for each channel across a batch of data.

    Arguments
    ---------
    input : complex-valued tensor
        The input complex-valued data is expected to be at least 2d, with
        shape [B, F, ...], where `B` is the batch dimension, `F` -- the
        channels/features, `...` -- the spatial dimensions (if present).

    running_mean : torch.tensor, or None
        The tensor with running mean statistics having shape [2, F]. Ignored
        if explicitly `None`.

    running_var : torch.tensor, or None
        The tensor with running real-imaginary covariance statistics having
        shape [2, 2, F]. Ignored if explicitly `None`.

    weight : torch.tensor, default=None
        The 2x2 weight matrix of the affine transformation of real and
        imaginary parts post normalization. Has shape [2, 2, F] . Ignored
        together with `bias` if explicitly `None`.

    bias : torch.tensor, or None
        The offest (bias) of the affine transformation of real and imaginary
        parts post normalization. Has shape [2, F] . Ignored together with
        `weight` if explicitly `None`.

    training : bool, default=True
        Determines whether to update running feature statistics, if they are
        provided, or use them instead of batch computed statistics. If `False`
        then `running_mean` and `running_var` MUST be provided.

    momentum : float, default=0.1
        The weight in the exponential moving average used to keep track of the
        running feature statistics.

    eps : float, default=1e-05
        The ridge coefficient to stabilise the estimate of the real-imaginary
        covariance.

    Details
    -------
    Has non standard interface for running stats and weight and bias of the
    affine transformation for purposes of improved memory locality (noticeable
    speedup both on host and device computations).
    """
    # check arguments
    assert (running_mean is None and running_var is None) or (
        running_mean is not None and running_var is not None
    )
    assert (weight is None and bias is None) or (
        weight is not None and bias is not None
    )

    # stack along the first axis
    x = torch.stack([input.real, input.imag], dim=0)

    # whiten and apply affine transformation
    z = whiten2x2(
        x,
        training=training,
        running_mean=running_mean,
        running_cov=running_var,
        momentum=momentum,
        nugget=eps,
    )

    if weight is not None and bias is not None:
        shape = 1, x.shape[2], *([1] * (x.dim() - 3))
        weight = weight.reshape(2, 2, *shape)
        z = torch.stack(
            [
                z[0] * weight[0, 0] + z[1] * weight[0, 1],
                z[0] * weight[1, 0] + z[1] * weight[1, 1],
            ],
            dim=0,
        ) + bias.reshape(2, *shape)

    return Cplx(z[0], z[1])


class _CplxBatchNorm(CplxToCplx):
    """The base clas for Complex-valeud batch normalization layer.

    Taken from `torch.nn.modules.batchnorm` verbatim.
    """

    def __init__(
        self,
        num_features,
        eps=1e-05,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super().__init__()

        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        if self.affine:
            self.weight = torch.nn.Parameter(torch.empty(2, 2, num_features))
            self.bias = torch.nn.Parameter(torch.empty(2, num_features))

        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        if self.track_running_stats:
            self.register_buffer("running_mean", torch.empty(2, num_features))
            self.register_buffer("running_var", torch.empty(2, 2, num_features))
            self.register_buffer(
                "num_batches_tracked", torch.tensor(0, dtype=torch.long)
            )

        else:
            self.register_parameter("running_mean", None)
            self.register_parameter("running_var", None)
            self.register_parameter("num_batches_tracked", None)

        self.reset_running_stats()
        self.reset_parameters()

    def reset_running_stats(self):
        if not self.track_running_stats:
            return

        self.num_batches_tracked.zero_()

        self.running_mean.zero_()
        self.running_var.copy_(torch.eye(2, 2).unsqueeze(-1))

    def reset_parameters(self):
        if not self.affine:
            return

        self.weight.data.copy_(torch.eye(2, 2).unsqueeze(-1))
        init.zeros_(self.bias)

    def _check_input_dim(self, input):
        raise NotImplementedError

    def forward(self, input):
        self._check_input_dim(input)

        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        return cplx_batch_norm(
            input,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            self.training or not self.track_running_stats,
            exponential_average_factor,
            self.eps,
        )

    def extra_repr(self):
        return (
            "{num_features}, eps={eps}, momentum={momentum}, affine={affine}, "
            "track_running_stats={track_running_stats}".format(**vars(self))
        )


class CplxBatchNorm1d(_CplxBatchNorm):
    """Complex-valued batch normalization for 2D or 3D data.
    See torch.nn.BatchNorm1d for details.
    """

    def _check_input_dim(self, input):
        if input.dim() != 2 and input.dim() != 3:
            raise ValueError(
                "expected 2D or 3D input (got {}D input)".format(input.dim())
            )


class CplxBatchNorm2d(_CplxBatchNorm):
    """Complex-valued batch normalization for 4D data.
    See torch.nn.BatchNorm2d for details.
    """

    def _check_input_dim(self, input):
        if input.dim() != 4:
            raise ValueError("expected 4D input (got {}D input)".format(input.dim()))


class CplxBatchNorm3d(_CplxBatchNorm):
    """Complex-valued batch normalization for 5D data.
    See torch.nn.BatchNorm3d for details.
    """

    def _check_input_dim(self, input):
        if input.dim() != 5:
            raise ValueError("expected 5D input (got {}D input)".format(input.dim()))