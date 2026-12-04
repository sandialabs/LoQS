#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3.1                                                                         #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################

import h5py
import numpy as np
import scipy.sparse as sps

from loqs.internal.serializable import (
    DeferredRef,
    EncodablePrimitives,
    INSTANCE_ATTRS_KEY,
    IncorrectDecodableTypeError,
    MisformedDecodableError,
)
from loqs.types import Int
from loqs.internal import Serializable, SERIALIZATION_VERSION
from loqs.internal.encoder import BaseEncoder
from loqs.internal.encoder.baseencoder import (
    NUMPY_SCALAR_TYPES,
    copy_cached_reference,
)
from loqs.internal.versioning import VersionedDecoder

# Per-shape version dispatch (see VersionedDecoder) -- one registry per
# encode_type. Version 2 introduces no new JSON shape (only class-location
# renames, handled inside Serializable), so every registry aliases 2 to 1.

# ---- json_serializable ----
_decode_json_serializable_shape = VersionedDecoder("json_serializable")


@_decode_json_serializable_shape.register(0)
def _decode_json_serializable_shape_v0(encoded):
    # No encode_type at all -- check for module/class but no as_type
    # (which would mean this is actually an encoded class, not object).
    assert "module" in encoded
    assert "class" in encoded
    assert not encoded.get("as_type", False)


@_decode_json_serializable_shape.register(1)
def _decode_json_serializable_shape_v1(encoded):
    assert encoded.get("encode_type", "") == "Serializable"


_decode_json_serializable_shape.alias(2, same_as=1)
_decode_json_serializable_shape.alias(3, same_as=2)


# ---- json_cached_obj ----
_decode_json_cached_obj_shape = VersionedDecoder("json_cached_obj")


@_decode_json_cached_obj_shape.register(0)
def _decode_json_cached_obj_shape_v0(encoded):
    assert "module" in encoded
    assert "class" in encoded
    assert not encoded.get("as_type", False)
    assert encoded.get("type", "") == "cached_object_reference"


@_decode_json_cached_obj_shape.register(1)
def _decode_json_cached_obj_shape_v1(encoded):
    assert encoded.get("encode_type", "") == "Serializable"
    if "cache_type" not in encoded:
        raise IncorrectDecodableTypeError("Not a cached object")
    assert encoded["cache_type"] in ["reference", "copy"]


_decode_json_cached_obj_shape.alias(2, same_as=1)
_decode_json_cached_obj_shape.alias(3, same_as=2)


# ---- json_iterable ----
_decode_json_iterable = VersionedDecoder("json_iterable")


@_decode_json_iterable.register(0)
def _decode_json_iterable_v0(encoded):
    # Version 0: bare list, no casting information.
    return encoded, "list"


@_decode_json_iterable.register(1)
def _decode_json_iterable_v1(encoded):
    assert encoded.get("encode_type", "") == "iterable"
    with BaseEncoder.assert_decode(fatal=True):
        iter_type = encoded.get("iterable_type", "")
        assert iter_type in ["list", "tuple", "set"]
        assert isinstance(encoded.get("items", None), list)
        items_to_decode = encoded["items"]
    return items_to_decode, iter_type


_decode_json_iterable.alias(2, same_as=1)
_decode_json_iterable.alias(3, same_as=2)


# ---- json_dict ----
_decode_json_dict = VersionedDecoder("json_dict")


@_decode_json_dict.register(0)
def _decode_json_dict_v0(encoded):
    # Also the catch-all for version 0 (never tagged): rule out
    # Serializable-obj/array shapes, which also decode as plain dicts.
    assert "module" not in encoded
    assert "class" not in encoded
    assert encoded.get("type", "") != "matrix"
    return encoded


# encoded.get("version", -1) returns -1 for any dict with no "version" key
# at all -- version 0's own sentinel, not a distinct version.
_decode_json_dict.alias(-1, same_as=0)


@_decode_json_dict.register(1)
def _decode_json_dict_v1(encoded):
    assert encoded.get("encode_type", "") == "dict"
    with BaseEncoder.assert_decode(fatal=True):
        assert isinstance(encoded.get("items", None), dict)
        items_to_decode = encoded["items"]
        assert isinstance(items_to_decode, dict)
    return items_to_decode


_decode_json_dict.alias(2, same_as=1)
_decode_json_dict.alias(3, same_as=2)


# ---- json_array ----
_decode_json_array = VersionedDecoder("json_array")


@_decode_json_array.register(0)
def _decode_json_array_v0(encoded):
    def _deserialize_mx_v0(mx):
        if isinstance(mx, dict):  # then a sparse mx
            assert mx["sparse_matrix_type"] == "csr"
            data = _deserialize_mx_v0(mx["data"])
            indices = _deserialize_mx_v0(mx["indices"])
            indptr = _deserialize_mx_v0(mx["indptr"])
            decoded = sps.csr_matrix(
                (data, indices, indptr), shape=mx["shape"]
            )
        else:
            basemx = np.array(mx)
            if (
                basemx.dtype.kind == "U"
            ):  # character type array => complex numbers as strings
                decoded = np.array([complex(x) for x in basemx.flat])
                decoded = decoded.reshape(basemx.shape)
            else:
                decoded = basemx
        return decoded

    return _deserialize_mx_v0(encoded["data"])


@_decode_json_array.register(1)
def _decode_json_array_v1(encoded):
    assert encoded.get("encode_type", "") == "array"
    with BaseEncoder.assert_decode(fatal=True):
        assert "data" in encoded
        assert "shape" in encoded
        assert "dtype" in encoded

    def _deserialize_matrix(mx, dtype, shape=None) -> np.ndarray:
        decoded = np.array(mx)
        if decoded.dtype.kind == "U":
            # character type array => complex numbers as strings
            decoded = np.array([complex(x) for x in decoded.flat])
        if shape is not None:
            decoded = decoded.reshape(shape)
        return decoded.astype(dtype)

    shape = encoded["shape"]
    dtype = np.dtype(getattr(np, encoded["dtype"]))  # type: ignore

    if isinstance(encoded, dict) and "sparse_matrix_type" in encoded:
        if encoded["sparse_matrix_type"] == "csr":
            data = _deserialize_matrix(encoded["data"], dtype)
            indices = _deserialize_matrix(encoded["indices"], dtype)
            indptr = _deserialize_matrix(encoded["indptr"], dtype)
            decoded = sps.csr_matrix((data, indices, indptr), shape=shape)
        else:
            raise MisformedDecodableError("Invalid sparse_matrix_type")
    else:
        decoded = _deserialize_matrix(encoded["data"], dtype, shape)

    return decoded


_decode_json_array.alias(2, same_as=1)
_decode_json_array.alias(3, same_as=2)


# ---- json_class ----
_decode_json_class_shape = VersionedDecoder("json_class")


@_decode_json_class_shape.register(0)
def _decode_json_class_shape_v0(encoded):
    assert "module" in encoded
    assert "class" in encoded
    assert encoded.get("as_type", False)


@_decode_json_class_shape.register(1)
def _decode_json_class_shape_v1(encoded):
    assert encoded.get("encode_type", "") == "class"


_decode_json_class_shape.alias(2, same_as=1)
_decode_json_class_shape.alias(3, same_as=2)


# ---- json_function ----
_decode_json_function_source = VersionedDecoder("json_function")


@_decode_json_function_source.register(0)
def _decode_json_function_source_v0(encoded):
    # Version 0: the raw string itself is the source, no wrapper dict.
    return encoded


@_decode_json_function_source.register(1)
def _decode_json_function_source_v1(encoded):
    assert encoded.get("encode_type", "") == "function"
    with BaseEncoder.assert_decode(fatal=True):
        assert "source" in encoded
        source = encoded.get("source", None)
    return source


_decode_json_function_source.alias(2, same_as=1)
_decode_json_function_source.alias(3, same_as=2)


# ---- json_primitive ----
_decode_json_primitive = VersionedDecoder("json_primitive")


@_decode_json_primitive.register(1)
def _decode_json_primitive_v1(encoded):
    assert encoded.get("encode_type", None) == "primitive"
    with BaseEncoder.assert_decode(fatal=True):
        assert "version" in encoded
        assert "value" in encoded
        value = encoded["value"]
        if "dtype" in encoded:
            dtype = np.dtype(encoded["dtype"])
            assert dtype.kind in "biufc"
            if dtype.kind == "c":
                return dtype.type(complex(*value))
            return dtype.type(value)
        if encoded.get("cast_to", None) == "complex":
            return complex(*value)
        assert isinstance(value, EncodablePrimitives)
    return value


_decode_json_primitive.alias(2, same_as=1)
_decode_json_primitive.alias(3, same_as=2)


class JSONEncoder(BaseEncoder):

    @staticmethod
    def encode_uncached_obj(
        to_encode,
        encode_cache=None,
        ignore_no_serialize_flags=False,
    ):
        assert isinstance(to_encode, Serializable)

        state = {
            "encode_type": "Serializable",
            "module": to_encode.__class__.__module__,
            "class": to_encode.__class__.__name__,
            "version": SERIALIZATION_VERSION,
        }

        # Encode attributes using the standard JSON encode method
        for serial_attr in to_encode._SERIALIZE_ATTRS:
            attr_value = to_encode._get_encoding_attr(
                serial_attr,
                ignore_no_serialize_flags=ignore_no_serialize_flags,
            )

            state[serial_attr] = Serializable.encode(
                attr_value,
                format="json",
                encode_cache=encode_cache,
                ignore_no_serialize_flags=ignore_no_serialize_flags,
            )

        instance_attrs = to_encode._instance_encoding_attrs()
        if instance_attrs is not None:
            state[INSTANCE_ATTRS_KEY] = Serializable.encode(
                instance_attrs,
                format="json",
                encode_cache=encode_cache,
                ignore_no_serialize_flags=ignore_no_serialize_flags,
            )

        return state

    @staticmethod
    def decode_uncached_obj(encoded, decode_cache=None) -> Serializable | dict:  # type: ignore
        """Decode a Serializable object from JSON format.

        Deserializes a Serializable object that was not previously cached.
        This method handles the core deserialization logic for Serializable objects,
        including attribute reconstruction, circular reference handling, and
        backwards compatibility with version 0 serialization format.

        Parameters
        ----------
        encoded : dict
            The JSON dictionary containing the encoded Serializable object.
            Should have 'encode_type' field set to 'Serializable' and
            contain keys for each serialized attribute.
        decode_cache : dict, optional
            Dictionary mapping cache IDs to decoded objects. Used to handle
            circular references and object caching during deserialization.

        Returns
        -------
        Serializable | dict
            The decoded Serializable object of the appropriate class, or
            the raw dictionary if it's a pygsti object (for backwards compatibility).

        Raises
        ------
        IncorrectDecodableTypeError
            If the encoded object is not a valid Serializable object.
        DecodableVersionError
            If the serialization version is not supported.
        ImportError
            If the class cannot be imported from the specified module.
        """
        # Check if right type for this version
        with JSONEncoder.assert_decode(fatal=False):
            assert isinstance(encoded, dict)
            # Version 0 compatibility, array dict doesn't have version in it
            assert not encoded.get("type", "") == "matrix"
            version = encoded.get("version", -1)
            _decode_json_serializable_shape(version, encoded)

        # Check if properly formed
        with JSONEncoder.assert_decode(fatal=True):
            assert "module" in encoded
            assert "class" in encoded
            # Cache type and id are not strictly required

        # pygsti also serialized objects that look exactly like this
        # For version 0 backwards compatibility, we cannot differentiate
        # except for module name being in pygsti
        if encoded["module"].startswith("pygsti"):
            # in this case, we want to return the raw dict as successful,
            # assuming that it is being deserialized elsewhere,
            # e.g. "model" in PyGSTiNoiseModel decoding
            return encoded

        # Get the class
        cls = Serializable._import_class(
            encoded["module"], encoded["class"], version
        )

        # Handle circular references by adding a placeholder to decode_cache early
        # This allows forward references to be resolved during attribute decoding
        cache_id = None
        if (
            version == 0 and encoded.get("type", "") == "cached_object_source"
        ) or encoded.get("cache_type", "") == "source":
            try:
                cache_id = encoded["cache_id"]

                decode_cache[cache_id] = DeferredRef(cache_id)  # type: ignore
            except (KeyError, TypeError):
                pass  # Not a source object, no need for early caching

        # Create the attribute dictionary for deserialization
        attr_dict = {}
        instance_attrs = None
        for k, v in encoded.items():
            # Skip metadata keys
            if version == 0:
                metadata_keys = [
                    "module",
                    "class",
                    "version",
                    "type",
                    "cache_id",
                ]

                # Other compatibility: QSimQuantumState internal data
                # should be matrix but might be encoded as a list
                # We need matrix handling to cast "U" type back to complex
                if k == "_qsim_dm_data" and isinstance(v, list):
                    v = {"type": "matrix", "data": v}
            else:
                metadata_keys = [
                    "module",
                    "class",
                    "version",
                    "encode_type",
                    "cache_type",
                    "cache_id",
                ]

            if k in metadata_keys:
                continue

            if k == INSTANCE_ATTRS_KEY:
                instance_attrs = Serializable.decode(
                    v, format="json", decode_cache=decode_cache
                )
                continue

            attr_dict[k] = Serializable.decode(
                v, format="json", decode_cache=decode_cache
            )

        # If our class is an Instruction, we also need to pass in version
        # so that imports can be updated properly on apply_fn/map_qubits_fn creation
        from loqs.core import Instruction

        if cls == Instruction:
            attr_dict["version"] = version

            # If we are version 0, we actually need to add type back in as well
            if version == 0:
                attr_dict["type"] = encoded["type"]

        # Create the object using its _from_decoded_attrs method
        decoded = cls._from_decoded_attrs(attr_dict)
        if instance_attrs is not None:
            decoded._restore_instance_attrs(instance_attrs)

        # Replace the placeholder with the actual object
        if cache_id is not None and cache_id in decode_cache:
            decode_cache[cache_id] = decoded  # type: ignore

        return decoded

    @staticmethod
    def encode_cached_obj(
        cache_id,
        cache_type="reference",
        reference_cache_id=None,
        source_cache_id=None,
        instance_attrs=None,
    ):
        """Encode a cached object reference in JSON format.

        This method creates a reference to an object that has already been serialized,
        avoiding duplicate storage of identical objects. Used for implementing object
        caching during serialization to improve efficiency and handle circular references.

        Parameters
        ----------
        cache_id : int
            The cache ID for this reference.
        cache_type : str, optional
            Type of cache reference, either 'reference' (multiple references to same object)
            or 'copy' (copy of an existing object). Default is 'reference'.
        reference_cache_id : int, optional
            For copy-type caching, the cache ID of the reference object.
        source_cache_id : int, optional
            For copy-type caching, the cache ID to assign to the copied object.
        instance_attrs : list[dict], optional
            For copy-type caching, the per-object values of the copied
            object and everything beneath it
            (`Serializable._subtree_instance_attrs`).

        Returns
        -------
        dict
            The JSON dictionary containing the encoded cached object reference.
        """
        result = {
            "encode_type": "Serializable",
            "version": SERIALIZATION_VERSION,
            "cache_type": cache_type,
        }

        if cache_type == "reference":
            result["cache_id"] = cache_id
        elif cache_type == "copy":
            result["reference_cache_id"] = reference_cache_id
            result["source_cache_id"] = source_cache_id
            if instance_attrs is not None:
                result[INSTANCE_ATTRS_KEY] = Serializable.encode(
                    instance_attrs, format="json"
                )

        return result

    @staticmethod
    def decode_cached_obj(encoded, decode_cache=None):  # noqa: C901
        """Decode a cached object reference from JSON format.

        This method handles the deserialization of object references that were
        cached during encoding to avoid duplicate serialization of identical objects.
        It supports both reference-type caching (where multiple references point to
        the same object) and copy-type caching (where objects with identical content
        are stored once and copied).

        Parameters
        ----------
        encoded : dict
            The JSON dictionary containing the encoded cached object reference.
            Should have 'encode_type' field set to 'Serializable' and
            'cache_type' field indicating the type of cache reference.
        decode_cache : dict, optional
            Dictionary mapping cache IDs to decoded objects. Used to resolve
            object references and handle circular references.

        Returns
        -------
        Serializable | DeferredRef
            The decoded object. If the referenced object is not yet available
            in the cache, returns a DeferredRef placeholder that will be
            resolved later.

        Raises
        ------
        IncorrectDecodableTypeError
            If the encoded object is not a valid cached object reference.
        DecodableVersionError
            If the serialization version is not supported.
        RuntimeError
            If object references cannot be resolved due to missing source objects.
        """
        # Check if right type for this version
        with JSONEncoder.assert_decode(fatal=False):
            assert isinstance(encoded, dict)
            assert "version" in encoded
            version = encoded["version"]
            _decode_json_cached_obj_shape(version, encoded)

        # Check if properly formed
        with JSONEncoder.assert_decode(fatal=True):
            cache_type = encoded.get(
                "cache_type", "reference"
            )  # Default to reference for backwards compatibility

            if cache_type == "reference":
                assert "cache_id" in encoded
            elif cache_type == "copy":
                assert "reference_cache_id" in encoded
                assert "source_cache_id" in encoded

        try:
            assert decode_cache is not None

            if cache_type == "reference":
                cache_id = encoded["cache_id"]
                # Try to get from cache; if missing, resolve on demand if supported
                if cache_id not in decode_cache:
                    if hasattr(decode_cache, "resolve"):
                        cached_obj = decode_cache.resolve(cache_id)
                    else:
                        raise KeyError(cache_id)
                else:
                    cached_obj = decode_cache[cache_id]
                return cached_obj
            elif cache_type == "copy":
                # Get the reference object and create a copy
                reference_cache_id = encoded["reference_cache_id"]
                source_cache_id = encoded["source_cache_id"]

                # Check if reference object is available
                if reference_cache_id not in decode_cache:
                    # Try to resolve on demand if supported
                    if hasattr(decode_cache, "resolve"):
                        reference_obj = decode_cache.resolve(
                            reference_cache_id
                        )
                    else:
                        # Reference object not available yet, create a placeholder
                        reference_obj = DeferredRef(reference_cache_id)
                else:
                    reference_obj = decode_cache[reference_cache_id]

                instance_attrs = None
                if INSTANCE_ATTRS_KEY in encoded:
                    instance_attrs = Serializable.decode(
                        encoded[INSTANCE_ATTRS_KEY],
                        format="json",
                        decode_cache=decode_cache,
                    )

                # Check if reference is a placeholder
                if isinstance(reference_obj, DeferredRef):
                    if instance_attrs is not None:
                        raise RuntimeError(
                            "A copy with instance attributes was read before "
                            "its source object, which cannot be copied yet."
                        )
                    # Create a new placeholder for the copy
                    copied_obj = DeferredRef(reference_obj.cache_id)
                else:
                    copied_obj = copy_cached_reference(
                        reference_obj, instance_attrs
                    )

                # Add the copy to cache
                decode_cache[source_cache_id] = copied_obj
                return copied_obj

        except AssertionError:
            raise RuntimeError("Object reference found but no cache provided.")
        except KeyError:
            raise RuntimeError(
                "Object reference found but source object not available."
            )

    @staticmethod
    def encode_iterable(
        to_encode,
        encode_cache=None,
        ignore_no_serialize_flags=False,
    ):
        if isinstance(to_encode, list):
            name = "list"
        elif isinstance(to_encode, set):
            name = "set"
        elif isinstance(to_encode, tuple):
            name = "tuple"
        else:
            raise ValueError(
                f"Type {type(to_encode)} not handled by encode_iterable"
            )

        encoded_items = []
        for item in to_encode:
            encoded_item = Serializable.encode(
                item,
                format="json",
                encode_cache=encode_cache,
                ignore_no_serialize_flags=ignore_no_serialize_flags,
            )
            encoded_items.append(encoded_item)

        return {
            "encode_type": "iterable",
            "version": SERIALIZATION_VERSION,
            "iterable_type": name,
            "items": encoded_items,
        }

    @staticmethod
    def decode_iterable(encoded, decode_cache=None):
        # Check if right type, and extract this version's (items, iter_type)
        with JSONEncoder.assert_decode(fatal=False):
            if isinstance(encoded, (list, tuple)):
                # We must assume that we are reading version 0 iterable
                version = 0
            else:
                assert isinstance(encoded, dict)
                version = encoded.get("version", -1)
            items_to_decode, iter_type = _decode_json_iterable(
                version, encoded
            )

        # Decode all items
        items = []
        for item in items_to_decode:  # type: ignore
            decoded_item = Serializable.decode(
                item, format="json", decode_cache=decode_cache
            )
            items.append(decoded_item)

        # Return the appropriate type
        if iter_type == "tuple":
            return tuple(items)
        elif iter_type == "set":
            return set(items)
        else:
            return items

    @staticmethod
    def encode_dict(
        to_encode,
        encode_cache=None,
        ignore_no_serialize_flags=False,
    ):
        """
        Encode a dictionary (JSON version).

        Parameters
        ----------
        d : dict
            The dictionary to encode.
        encode_cache : dict
            Dictionary mapping object hashes to serialization IDs.
        ignore_no_serialize_flags : bool
            Whether to ignore serialization flags.

        Returns
        -------
        dict
            The JSON dictionary with the encoded dictionary.
        """
        encoded_dict = {
            "encode_type": "dict",
            "version": SERIALIZATION_VERSION,
            "items": {},
        }
        for k, v in to_encode.items():
            if isinstance(k, NUMPY_SCALAR_TYPES):
                raise TypeError(
                    f"Cannot encode a numpy scalar dict key ({k!r}) in JSON; "
                    f"JSON keys are strings"
                )
            # Handle tuple keys by converting to strings
            if isinstance(k, tuple):
                encoded_k = str(k)
            else:
                encoded_k = k
            encoded_dict["items"][encoded_k] = Serializable.encode(
                v,
                format="json",
                encode_cache=encode_cache,
                ignore_no_serialize_flags=ignore_no_serialize_flags,
            )
        return encoded_dict

    @staticmethod
    def decode_dict(encoded, decode_cache=None):
        # Check if right type, and extract this version's items dict
        with JSONEncoder.assert_decode(fatal=False):
            assert isinstance(encoded, dict)
            version = encoded.get("version", -1)
            items_to_decode = _decode_json_dict(version, encoded)

        decoded_dict = {}
        for k, v in items_to_decode.items():

            # Handle tuple keys
            if isinstance(k, str) and k.startswith("(") and k.endswith(")"):
                import ast

                try:
                    decoded_k = ast.literal_eval(k)
                except (ValueError, SyntaxError):
                    decoded_k = k
            else:
                decoded_k = k

            decoded_v = Serializable.decode(
                v, format="json", decode_cache=decode_cache
            )
            decoded_dict[decoded_k] = decoded_v

        return decoded_dict

    @staticmethod
    def encode_array(to_encode):
        """Encode NumPy arrays and SciPy sparse matrices to JSON format.

        Serializes array data to JSON-compatible structures. Handles both dense
        and sparse matrices, with special handling for complex numbers and
        type preservation.

        Parameters
        ----------
        to_encode : EncodableArrays
            The array to encode. Can be a NumPy array (np.ndarray) or SciPy sparse matrix.

        Returns
        -------
        dict
            The JSON dictionary containing the encoded array data.

        Raises
        ------
        ValueError
            If the array type is not supported.
        """

        def _serialize_matrix_component(arr):
            """Inline helper for serializing matrix components."""
            if arr is None:
                return None
            if np.iscomplexobj(arr):
                return [str(x) for x in arr.flatten().tolist()]
            elif arr.dtype == Int:
                return [int(x) for x in arr.flatten().tolist()]
            else:
                return arr.flatten().tolist()

        if sps.issparse(to_encode):
            csr_mx = sps.csr_matrix(to_encode)
            array_data = {
                "sparse_matrix_type": "csr",
                "data": _serialize_matrix_component(csr_mx.data),
                "indices": _serialize_matrix_component(csr_mx.indices),
                "indptr": _serialize_matrix_component(csr_mx.indptr),
                "dtype": str(csr_mx.dtype),
                "shape": csr_mx.shape,
            }
        elif isinstance(to_encode, np.ndarray):
            array_data = {
                "data": _serialize_matrix_component(to_encode),
                "shape": to_encode.shape,
                "dtype": str(to_encode.dtype),
            }
        else:
            raise ValueError(
                f"Type {type(to_encode)} not handled by encode_array"
            )

        array_data["encode_type"] = "array"
        array_data["version"] = SERIALIZATION_VERSION

        return array_data

    @staticmethod
    def decode_array(encoded):
        """
        Decode matrix data (JSON version).

        Parameters
        ----------
        json_dict : dict
            The JSON dictionary containing the matrix.

        Returns
        -------
        Any
            The decoded matrix.
        """
        # Check if right type, then decode via this version's decoder
        with JSONEncoder.assert_decode(fatal=False):
            assert isinstance(encoded, dict)
            # module and class being in here means its a Serializable
            assert "module" not in encoded
            assert "class" not in encoded
            version = encoded.get("version", -1)
            if version == -1 and encoded.get("type", "") == "matrix":
                # Version 0 assumes any dict with type: matrix is an array type
                version = 0
            return _decode_json_array(version, encoded)

    @staticmethod
    def encode_class(to_encode):
        """
        Encode a class/type (JSON version).

        Parameters
        ----------
        to_encode : type
            The class/type to encode.

        Returns
        -------
        dict
            The JSON dictionary with the encoded class.
        """
        assert isinstance(to_encode, type)
        return {
            "encode_type": "class",
            "module": to_encode.__module__,
            "class": to_encode.__name__,
            "version": SERIALIZATION_VERSION,
        }

    @staticmethod
    def decode_class(encoded):
        """
        Decode a class/type (JSON version).

        Parameters
        ----------
        json_dict : dict
            The JSON dictionary containing the class.

        Returns
        -------
        type
            The decoded class.
        """
        # Check if right type for this version
        with JSONEncoder.assert_decode(fatal=False):
            assert isinstance(encoded, dict)
            version = encoded.get("version", -1)
            _decode_json_class_shape(version, encoded)

        # Check if properly formed (common to every version so far)
        with JSONEncoder.assert_decode(fatal=True):
            assert "module" in encoded
            assert "class" in encoded

        return Serializable._import_class(
            encoded["module"], encoded["class"], version
        )

    @staticmethod
    def encode_function(to_encode):
        """
        Encode a callable function (JSON version).

        Parameters
        ----------
        func : callable
            The function to encode.

        Returns
        -------
        dict
            The JSON dictionary with the encoded function.
        """
        assert callable(to_encode)
        return {
            "encode_type": "function",
            "version": SERIALIZATION_VERSION,
            "source": Serializable._get_function_str(to_encode),
        }

    @staticmethod
    def decode_function(encoded):
        """
        Decode a callable function (JSON version).

        Parameters
        ----------
        encoded : dict
            The JSON dictionary containing the function.

        Returns
        -------
        callable
            The decoded function.
        """
        # Check if right type, and extract this version's source string
        with JSONEncoder.assert_decode(fatal=False):
            # Version 0 assumes any string with def is a function
            if isinstance(encoded, str) and "def " in encoded:
                version = 0
            else:
                assert isinstance(encoded, dict)
                version = encoded.get("version", -1)
            source = _decode_json_function_source(version, encoded)

        assert isinstance(source, str)
        return Serializable._eval_function_str(source, version)

    @staticmethod
    def encode_primitive(to_encode):
        """
        Encode a primitive value (JSON version).

        Emits bare bools/ints/floats/None directly, since JSON's own type
        system already distinguishes them and `decode_primitive`'s "not a
        dict" case already treats a bare value as a primitive. Strings stay
        wrapped: `decode_function`'s legacy heuristic (needed for real
        `SERIALIZATION_VERSION` 0 files, which recorded function source as
        unwrapped strings) can't tell a bare string containing "def " apart
        from real function source stored deliberately as a plain string
        attribute elsewhere in this codebase -- keeping strings wrapped
        avoids that collision, since a dict never matches that heuristic.

        Numpy scalars keep their dtype, written in a wrapper with a `dtype`
        field, and Python `complex` values are tagged `cast_to: "complex"`.
        A numpy scalar that can't be stored exactly (a `timedelta64`, or a
        floating or complex type wider than 64 or 128 bits) raises
        `ValueError`.

        Parameters
        ----------
        to_encode : Any
            The primitive value to encode.

        Returns
        -------
        Any
            The primitive value directly (for JSON), except strings, numpy
            scalars and `complex`, which use the
            `{"encode_type": "primitive", ...}` wrapper.
        """
        # Exact Python types first: `np.float64` subclasses `float` and
        # `np.complex128` subclasses `complex`, so they must not match here.
        t = type(to_encode)
        if t is bool or t is int or t is float or to_encode is None:
            return to_encode
        if t is str:
            return {
                "encode_type": "primitive",
                "version": SERIALIZATION_VERSION,
                "value": to_encode,
            }

        if isinstance(to_encode, NUMPY_SCALAR_TYPES):
            dtype = to_encode.dtype
            if dtype.kind not in "biufc":
                raise ValueError(
                    f"Cannot encode a numpy scalar of dtype {dtype} in JSON"
                )
            if (dtype.kind == "f" and dtype.itemsize > 8) or (
                dtype.kind == "c" and dtype.itemsize > 16
            ):
                raise ValueError(
                    f"Cannot store a numpy scalar of dtype {dtype} exactly "
                    f"in JSON"
                )
            if dtype.kind == "c":
                value = [float(to_encode.real), float(to_encode.imag)]
            else:
                value = to_encode.item()
            return {
                "encode_type": "primitive",
                "version": SERIALIZATION_VERSION,
                "value": value,
                "dtype": dtype.name,
            }

        if isinstance(to_encode, complex):
            return {
                "encode_type": "primitive",
                "version": SERIALIZATION_VERSION,
                "value": [to_encode.real, to_encode.imag],
                "cast_to": "complex",
            }

        # Subclasses of the Python primitives (e.g. an `IntEnum`)
        if isinstance(to_encode, bool):
            return bool(to_encode)
        elif isinstance(to_encode, int):
            return int(to_encode)
        elif isinstance(to_encode, str):
            return {
                "encode_type": "primitive",
                "version": SERIALIZATION_VERSION,
                "value": to_encode,
            }
        elif isinstance(to_encode, float):
            return float(to_encode)

        return to_encode

    @staticmethod
    def decode_primitive(encoded):
        """
        Decode a primitive value (JSON version).

        Parameters
        ----------
        json_dict : dict
            The JSON dictionary containing the primitive.

        Returns
        -------
        Any
            The decoded primitive value.
        """
        # Check if right type
        with JSONEncoder.assert_decode(fatal=False):
            if not isinstance(encoded, (dict, h5py.Group)):
                # Must assume this is a version 0 primitive
                # Return immediately
                return encoded

            assert isinstance(encoded, dict)
            version = encoded.get("version", -1)
            return _decode_json_primitive(version, encoded)
